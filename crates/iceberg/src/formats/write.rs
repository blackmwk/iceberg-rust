// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use futures::Future;
use futures::future::BoxFuture;
use typed_builder::TypedBuilder;

use crate::encryption::{SecureKey, StandardKeyMetadata};
use crate::error::invalid_data;
use crate::io::OutputFile;
use crate::metadata_columns::RESERVED_FIELD_ID_DELETE_FILE_PATH;
use crate::spec::{
    DEFAULT_PARTITION_SPEC_ID, DataContentType, DataFile, DataFileBuilder, PartitionSpec,
    PrimitiveLiteral, PrimitiveType, Schema, SchemaRef, SortOrder, Struct, Type,
};
use crate::writer::base_writer::equality_delete_writer::validate_equality_ids;
use crate::writer::base_writer::position_delete_writer::position_delete_schema;
use crate::{Error, ErrorKind, Result};

/// Resolves the encryption key and AAD prefix for a single output file.
pub fn resolve_encryption_key_metadata(
    key_metadata: Option<StandardKeyMetadata>,
    encryption_key: Option<SecureKey>,
    aad_prefix: Option<Box<[u8]>>,
) -> Result<Option<StandardKeyMetadata>> {
    match (key_metadata, encryption_key, aad_prefix) {
        (None, None, None) => Ok(None),
        (None, None, Some(_)) => Err(invalid_data!(
            "AAD prefix cannot be set without a file encryption key or key metadata"
        )),
        (Some(km), None, None) => Ok(Some(km)),
        (Some(km), None, Some(aad)) => Ok(Some(km.with_aad_prefix(&aad))),
        (existing, Some(key), aad) => {
            let mut km = StandardKeyMetadata::from(key);
            if let Some(aad) = aad {
                km = km.with_aad_prefix(&aad);
            } else if let Some(prev) = existing.as_ref().and_then(|m| m.aad_prefix()) {
                km = km.with_aad_prefix(prev);
            }
            Ok(Some(km))
        }
    }
}

/// Checks that the output location can be used with the requested overwrite policy.
pub async fn ensure_output_writable(output_file: &OutputFile, overwrite: bool) -> Result<()> {
    if !overwrite && output_file.exists().await? {
        return Err(Error::new(
            ErrorKind::PreconditionFailed,
            format!(
                "Already exists, cannot overwrite: {}",
                output_file.location()
            ),
        ));
    }
    Ok(())
}

/// Writes records or batches to one physical file.
pub trait FileAppender: Send + 'static {
    /// In-memory record or batch accepted by this appender.
    type Data: Send + 'static;

    /// Appends a batch or record to the open file.
    fn write(&mut self, data: &Self::Data) -> impl Future<Output = Result<()>> + Send;

    /// Number of rows written to this file so far.
    fn current_row_num(&self) -> usize;

    /// Bytes buffered or flushed for this file so far.
    fn current_written_size(&self) -> usize;

    /// Flushes and closes the file, returning its physical metadata and statistics.
    fn close(self) -> impl Future<Output = Result<DataFileBuilder>> + Send;
}

/// A [`FileAppender`] that accepts records or batches of its associated data type.
pub trait DynFileAppender: Send + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;

    /// Appends a record or batch to the open file.
    fn write<'a>(&'a mut self, data: &'a Self::Data) -> BoxFuture<'a, Result<()>>;
    /// Number of rows written to this file so far.
    fn current_row_num(&self) -> usize;
    /// Bytes buffered or flushed for this file so far.
    fn current_written_size(&self) -> usize;
    /// Finalizes the file and returns its physical metadata and statistics.
    fn close(self: Box<Self>) -> BoxFuture<'static, Result<DataFileBuilder>>;
}

impl<W: FileAppender> DynFileAppender for W {
    type Data = W::Data;

    fn write<'a>(&'a mut self, data: &'a W::Data) -> BoxFuture<'a, Result<()>> {
        Box::pin(FileAppender::write(self, data))
    }

    fn current_row_num(&self) -> usize {
        FileAppender::current_row_num(self)
    }

    fn current_written_size(&self) -> usize {
        FileAppender::current_written_size(self)
    }

    fn close(self: Box<Self>) -> BoxFuture<'static, Result<DataFileBuilder>> {
        Box::pin(FileAppender::close(*self))
    }
}

/// Output file and options for one write.
#[derive(TypedBuilder)]
#[builder(field_defaults(setter(prefix = "with_")))]
#[non_exhaustive]
pub struct WriterBuilderContext<S> {
    output_file: OutputFile,
    #[builder(default, setter(strip_option))]
    schema: Option<SchemaRef>,
    #[builder(default, setter(strip_option))]
    engine_schema: Option<S>,
    #[builder(default)]
    content: DataContentType,
    #[builder(default)]
    properties: HashMap<String, String>,
    #[builder(default)]
    metadata: HashMap<String, String>,
    #[builder(default)]
    overwrite: bool,
    #[builder(default, setter(strip_option))]
    key_metadata: Option<StandardKeyMetadata>,
    #[builder(default, setter(strip_option))]
    encryption_key: Option<SecureKey>,
    #[builder(default, setter(strip_option, into))]
    aad_prefix: Option<Box<[u8]>>,
}

impl<S> WriterBuilderContext<S> {
    /// Creates a context for writing a new data file with default options.
    pub fn new(output_file: OutputFile) -> Self {
        Self::builder().with_output_file(output_file).build()
    }

    /// File to write.
    pub fn output_file(&self) -> &OutputFile {
        &self.output_file
    }

    /// Iceberg schema of the file.
    pub fn schema(&self) -> Option<&SchemaRef> {
        self.schema.as_ref()
    }

    /// Engine schema accepted by the writer.
    pub fn engine_schema(&self) -> Option<&S> {
        self.engine_schema.as_ref()
    }

    /// Iceberg content type to record in the file metadata.
    pub fn content(&self) -> DataContentType {
        self.content
    }

    /// Format-specific writer properties.
    pub fn properties(&self) -> &HashMap<String, String> {
        &self.properties
    }

    /// Key-value entries for the file header or footer.
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// Whether the target file may be overwritten.
    pub fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Key metadata for encrypting the file.
    pub fn key_metadata(&self) -> Option<&StandardKeyMetadata> {
        self.key_metadata.as_ref()
    }

    /// Data encryption key for the file.
    pub fn encryption_key(&self) -> Option<&SecureKey> {
        self.encryption_key.as_ref()
    }

    /// Additional authenticated data prefix for encryption.
    pub fn aad_prefix(&self) -> Option<&[u8]> {
        self.aad_prefix.as_deref()
    }

    /// Transfers the output file to the appender.
    pub fn into_output_file(self) -> OutputFile {
        self.output_file
    }

    /// Takes the engine schema for the appender.
    pub fn take_engine_schema(&mut self) -> Option<S> {
        self.engine_schema.take()
    }

    /// Transfers the output file and its resolved encryption key metadata to the appender.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::DataInvalid`] if an AAD prefix has no associated key.
    pub fn into_output_file_with_key_metadata(
        self,
    ) -> Result<(OutputFile, Option<StandardKeyMetadata>)> {
        let key_metadata = resolve_encryption_key_metadata(
            self.key_metadata,
            self.encryption_key,
            self.aad_prefix,
        )?;
        Ok((self.output_file, key_metadata))
    }
}

/// Opens a typed file appender for one output file.
pub trait FormatWriteBuilder: Send + Sync + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;
    /// File appender returned by this builder.
    type Writer: FileAppender<Data = Self::Data>;

    /// Opens the output file using the supplied options.
    fn build(
        &self,
        context: WriterBuilderContext<Self::Schema>,
    ) -> impl Future<Output = Result<Self::Writer>> + Send;
}

/// A [`FormatWriteBuilder`] with its concrete appender type erased.
pub trait DynFormatWriteBuilder: Send + Sync + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;

    /// Opens an appender for this output file.
    fn build(
        &self,
        context: WriterBuilderContext<Self::Schema>,
    ) -> BoxFuture<'_, Result<Box<dyn DynFileAppender<Data = Self::Data>>>>;
}

impl<B: FormatWriteBuilder> DynFormatWriteBuilder for B {
    type Data = B::Data;
    type Schema = B::Schema;

    fn build(
        &self,
        context: WriterBuilderContext<B::Schema>,
    ) -> BoxFuture<'_, Result<Box<dyn DynFileAppender<Data = B::Data>>>> {
        Box::pin(async move {
            let writer = FormatWriteBuilder::build(self, context).await?;
            Ok(Box::new(writer) as Box<dyn DynFileAppender<Data = B::Data>>)
        })
    }
}

/// Fluent builder for creating a format-specific [`FileAppender`].
pub struct ModelWriteBuilder<D, S = ()> {
    builder: Arc<dyn DynFormatWriteBuilder<Data = D, Schema = S>>,
    context: WriterBuilderContext<S>,
}

impl<D, S> fmt::Debug for ModelWriteBuilder<D, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelWriteBuilder").finish_non_exhaustive()
    }
}

impl<D, S> ModelWriteBuilder<D, S>
where
    D: Send + 'static,
    S: Send + Sync + 'static,
{
    pub(crate) fn new(
        builder: Arc<dyn DynFormatWriteBuilder<Data = D, Schema = S>>,
        output_file: OutputFile,
    ) -> Self {
        Self {
            builder,
            context: WriterBuilderContext::new(output_file),
        }
    }

    /// Sets the Iceberg schema of the file to write.
    pub fn schema(mut self, schema: SchemaRef) -> Self {
        self.context.schema = Some(schema);
        self
    }

    /// Sets the engine-specific schema representation accepted by the writer.
    pub fn engine_schema(mut self, schema: S) -> Self {
        self.context.engine_schema = Some(schema);
        self
    }

    /// Sets the target Iceberg file content type.
    pub fn content(mut self, content: DataContentType) -> Self {
        self.context.content = content;
        self
    }

    /// Sets a writer configuration property; unknown keys are ignored.
    pub fn set(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.context.properties.insert(key.into(), value.into());
        self
    }

    /// Sets multiple writer configuration properties; unknown keys are ignored.
    pub fn set_all<I, K, V>(mut self, properties: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        for (key, value) in properties {
            self.context.properties.insert(key.into(), value.into());
        }
        self
    }

    /// Sets a key-value entry in the created file's metadata.
    pub fn meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.context.metadata.insert(key.into(), value.into());
        self
    }

    /// Sets multiple key-value entries in the created file's metadata.
    pub fn meta_all<I, K, V>(mut self, properties: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        for (key, value) in properties {
            self.context.metadata.insert(key.into(), value.into());
        }
        self
    }

    /// Allows overwriting the target file if it already exists.
    pub fn overwrite(mut self) -> Self {
        self.context.overwrite = true;
        self
    }

    /// Sets [`StandardKeyMetadata`] for encrypting the file.
    pub fn key_metadata(mut self, key_metadata: StandardKeyMetadata) -> Self {
        self.context.key_metadata = Some(key_metadata);
        self
    }

    /// Sets the Data Encryption Key used to encrypt the file.
    pub fn with_file_encryption_key(mut self, encryption_key: SecureKey) -> Self {
        self.context.encryption_key = Some(encryption_key);
        self
    }

    /// Sets the AAD prefix used when encrypting the file.
    pub fn with_aad_prefix(mut self, aad_prefix: impl Into<Box<[u8]>>) -> Self {
        self.context.aad_prefix = Some(aad_prefix.into());
        self
    }

    /// Validates configuration and opens a [`FileAppender`].
    pub async fn build(self) -> Result<Box<dyn DynFileAppender<Data = D>>> {
        self.builder.build(self.context).await
    }
}

struct ContentMetadata {
    spec_id: i32,
    partition: Struct,
    sort_order_id: Option<i32>,
}

fn resolve_partition_metadata(
    spec: Option<PartitionSpec>,
    partition: Option<Struct>,
    sort_order: Option<SortOrder>,
) -> Result<ContentMetadata> {
    let (spec_id, partition) = match (spec, partition) {
        (None, None) => (DEFAULT_PARTITION_SPEC_ID, Struct::empty()),
        (None, Some(part)) if part.fields().is_empty() => (DEFAULT_PARTITION_SPEC_ID, part),
        (None, Some(_)) => {
            return Err(invalid_data!(
                "Partition values provided without a partition spec"
            ));
        }
        (Some(spec), None) if spec.is_unpartitioned() => (spec.spec_id(), Struct::empty()),
        (Some(spec), None) => {
            return Err(invalid_data!(
                "Partition values are required for partitioned spec {}",
                spec.spec_id()
            ));
        }
        (Some(spec), Some(part)) => {
            if part.fields().len() != spec.fields().len() {
                return Err(invalid_data!(
                    "Partition tuple length {} does not match spec {} field count {}",
                    part.fields().len(),
                    spec.spec_id(),
                    spec.fields().len()
                ));
            }
            (spec.spec_id(), part)
        }
    };

    let sort_order_id = sort_order
        .filter(|order| !order.is_unsorted())
        .and_then(|order| i32::try_from(order.order_id).ok());

    Ok(ContentMetadata {
        spec_id,
        partition,
        sort_order_id,
    })
}

fn validate_equality_field_types(equality_ids: &[i32], schema: &Schema) -> Result<()> {
    validate_equality_ids(equality_ids, schema)?;
    let mut map_or_list_descendants = Vec::new();
    collect_non_struct_nested_field_ids(schema.as_struct().fields(), &mut map_or_list_descendants);
    for &id in equality_ids {
        if map_or_list_descendants.contains(&id) {
            return Err(invalid_data!(
                "Equality delete field id {id} cannot be nested inside a list or map"
            ));
        }
        let field = schema
            .field_by_id(id)
            .ok_or_else(|| invalid_data!("Invalid equality delete field id: {id}"))?;
        match field.field_type.as_ref() {
            Type::Primitive(PrimitiveType::Float | PrimitiveType::Double) => {
                return Err(invalid_data!(
                    "Equality delete field `{}` (id {id}) cannot have floating-point type {}",
                    field.name,
                    field.field_type
                ));
            }
            Type::Primitive(_) => {}
            other => {
                return Err(invalid_data!(
                    "Equality delete field `{}` (id {id}) must be a primitive type, got {other}",
                    field.name
                ));
            }
        }
    }
    Ok(())
}

fn collect_non_struct_nested_field_ids(
    fields: &[crate::spec::NestedFieldRef],
    disallowed: &mut Vec<i32>,
) {
    for field in fields {
        match field.field_type.as_ref() {
            Type::Struct(s) => collect_non_struct_nested_field_ids(s.fields(), disallowed),
            Type::List(list) => collect_all_field_ids(&list.element_field, disallowed),
            Type::Map(map) => {
                collect_all_field_ids(&map.key_field, disallowed);
                collect_all_field_ids(&map.value_field, disallowed);
            }
            Type::Primitive(_) | Type::Variant(_) => {}
        }
    }
}

fn collect_all_field_ids(field: &crate::spec::NestedFieldRef, ids: &mut Vec<i32>) {
    ids.push(field.id);
    match field.field_type.as_ref() {
        Type::Struct(s) => {
            for child in s.fields() {
                collect_all_field_ids(child, ids);
            }
        }
        Type::List(list) => collect_all_field_ids(&list.element_field, ids),
        Type::Map(map) => {
            collect_all_field_ids(&map.key_field, ids);
            collect_all_field_ids(&map.value_field, ids);
        }
        Type::Primitive(_) | Type::Variant(_) => {}
    }
}

/// Builder for creating a single-file [`DataWriter`].
pub struct DataWriteBuilder<D, S = ()> {
    model_builder: ModelWriteBuilder<D, S>,
    schema: Option<SchemaRef>,
    spec: Option<PartitionSpec>,
    partition: Option<Struct>,
    sort_order: Option<SortOrder>,
}

impl<D, S> fmt::Debug for DataWriteBuilder<D, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DataWriteBuilder").finish_non_exhaustive()
    }
}

impl<D, S> DataWriteBuilder<D, S>
where
    D: Send + 'static,
    S: Send + Sync + 'static,
{
    pub(crate) fn new(model_builder: ModelWriteBuilder<D, S>) -> Self {
        Self {
            model_builder: model_builder.content(DataContentType::Data),
            schema: None,
            spec: None,
            partition: None,
            sort_order: None,
        }
    }

    /// Sets the Iceberg schema of the data file.
    pub fn schema(mut self, schema: SchemaRef) -> Self {
        self.schema = Some(schema.clone());
        self.model_builder = self.model_builder.schema(schema);
        self
    }

    /// Sets the engine-specific schema representation accepted by the writer.
    pub fn engine_schema(mut self, schema: S) -> Self {
        self.model_builder = self.model_builder.engine_schema(schema);
        self
    }

    /// Sets the partition spec for the output [`DataFile`].
    pub fn spec(mut self, spec: PartitionSpec) -> Self {
        self.spec = Some(spec);
        self
    }

    /// Sets the partition tuple for the output [`DataFile`].
    pub fn partition(mut self, partition: Struct) -> Self {
        self.partition = Some(partition);
        self
    }

    /// Sets the sort order recorded on the output [`DataFile`].
    pub fn sort_order(mut self, sort_order: SortOrder) -> Self {
        self.sort_order = Some(sort_order);
        self
    }

    /// Sets a writer configuration property; unknown keys are ignored.
    pub fn set(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.model_builder = self.model_builder.set(key, value);
        self
    }

    /// Sets multiple writer configuration properties; unknown keys are ignored.
    pub fn set_all<I, K, V>(mut self, properties: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.model_builder = self.model_builder.set_all(properties);
        self
    }

    /// Sets a key-value entry in the created file's metadata.
    pub fn meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.model_builder = self.model_builder.meta(key, value);
        self
    }

    /// Sets multiple key-value entries in the created file's metadata.
    pub fn meta_all<I, K, V>(mut self, properties: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.model_builder = self.model_builder.meta_all(properties);
        self
    }

    /// Allows overwriting the target file if it already exists.
    pub fn overwrite(mut self) -> Self {
        self.model_builder = self.model_builder.overwrite();
        self
    }

    /// Sets [`StandardKeyMetadata`] for encrypting the file.
    pub fn key_metadata(mut self, key_metadata: StandardKeyMetadata) -> Self {
        self.model_builder = self.model_builder.key_metadata(key_metadata);
        self
    }

    /// Sets the Data Encryption Key used to encrypt the file.
    pub fn with_file_encryption_key(mut self, encryption_key: SecureKey) -> Self {
        self.model_builder = self.model_builder.with_file_encryption_key(encryption_key);
        self
    }

    /// Sets the AAD prefix used when encrypting the file.
    pub fn with_aad_prefix(mut self, aad_prefix: impl Into<Box<[u8]>>) -> Self {
        self.model_builder = self.model_builder.with_aad_prefix(aad_prefix);
        self
    }

    /// Validates configuration and builds the [`DataWriter`].
    pub async fn build(self) -> Result<DataWriter<D>> {
        if self.schema.is_none() {
            return Err(invalid_data!("Schema must be set for DataWriteBuilder"));
        }
        let metadata = resolve_partition_metadata(self.spec, self.partition, self.sort_order)?;
        let appender = self.model_builder.build().await?;
        Ok(DataWriter { appender, metadata })
    }
}

/// Single-file writer producing an Iceberg [`DataFile`] with [`DataContentType::Data`].
pub struct DataWriter<D: Send + 'static> {
    appender: Box<dyn DynFileAppender<Data = D>>,
    metadata: ContentMetadata,
}

impl<D: Send + 'static> fmt::Debug for DataWriter<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DataWriter").finish_non_exhaustive()
    }
}

impl<D: Send + 'static> DataWriter<D> {
    /// Appends a batch or record to the data file.
    pub async fn write(&mut self, data: &D) -> Result<()> {
        self.appender.write(data).await
    }

    /// Number of rows written so far.
    pub fn current_row_num(&self) -> usize {
        self.appender.current_row_num()
    }

    /// Bytes buffered or flushed so far.
    pub fn current_written_size(&self) -> usize {
        self.appender.current_written_size()
    }

    /// Closes the file and returns the finalized [`DataFile`].
    pub async fn close(self) -> Result<DataFile> {
        let mut builder = self.appender.close().await?;
        builder
            .content(DataContentType::Data)
            .partition(self.metadata.partition)
            .partition_spec_id(self.metadata.spec_id);
        if let Some(sort_order_id) = self.metadata.sort_order_id {
            builder.sort_order_id(sort_order_id);
        }
        builder
            .build()
            .map_err(|e| invalid_data!("Failed to build data file: {e}"))
    }
}

/// Builder for creating a single-file [`EqualityDeleteWriter`].
pub struct EqualityDeleteWriteBuilder<D, S = ()> {
    model_builder: ModelWriteBuilder<D, S>,
    schema: Option<SchemaRef>,
    equality_field_ids: Option<Vec<i32>>,
    spec: Option<PartitionSpec>,
    partition: Option<Struct>,
    sort_order: Option<SortOrder>,
}

impl<D, S> fmt::Debug for EqualityDeleteWriteBuilder<D, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EqualityDeleteWriteBuilder")
            .finish_non_exhaustive()
    }
}

impl<D, S> EqualityDeleteWriteBuilder<D, S>
where
    D: Send + 'static,
    S: Send + Sync + 'static,
{
    pub(crate) fn new(model_builder: ModelWriteBuilder<D, S>) -> Self {
        Self {
            model_builder: model_builder.content(DataContentType::EqualityDeletes),
            schema: None,
            equality_field_ids: None,
            spec: None,
            partition: None,
            sort_order: None,
        }
    }

    /// Sets the Iceberg schema of the equality delete file.
    pub fn schema(mut self, schema: SchemaRef) -> Self {
        self.schema = Some(schema.clone());
        self.model_builder = self.model_builder.schema(schema);
        self
    }

    /// Sets the engine-specific schema representation accepted by the writer.
    pub fn engine_schema(mut self, schema: S) -> Self {
        self.model_builder = self.model_builder.engine_schema(schema);
        self
    }

    /// Sets the field IDs used to match deleted rows.
    pub fn equality_field_ids(mut self, field_ids: impl IntoIterator<Item = i32>) -> Self {
        self.equality_field_ids = Some(field_ids.into_iter().collect());
        self
    }

    /// Sets the partition spec for the output [`DataFile`].
    pub fn spec(mut self, spec: PartitionSpec) -> Self {
        self.spec = Some(spec);
        self
    }

    /// Sets the partition tuple for the output [`DataFile`].
    pub fn partition(mut self, partition: Struct) -> Self {
        self.partition = Some(partition);
        self
    }

    /// Sets the sort order recorded on the output [`DataFile`].
    pub fn sort_order(mut self, sort_order: SortOrder) -> Self {
        self.sort_order = Some(sort_order);
        self
    }

    /// Sets a writer configuration property; unknown keys are ignored.
    pub fn set(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.model_builder = self.model_builder.set(key, value);
        self
    }

    /// Sets multiple writer configuration properties; unknown keys are ignored.
    pub fn set_all<I, K, V>(mut self, properties: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.model_builder = self.model_builder.set_all(properties);
        self
    }

    /// Sets a key-value entry in the created file's metadata.
    pub fn meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.model_builder = self.model_builder.meta(key, value);
        self
    }

    /// Sets multiple key-value entries in the created file's metadata.
    pub fn meta_all<I, K, V>(mut self, properties: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.model_builder = self.model_builder.meta_all(properties);
        self
    }

    /// Allows overwriting the target file if it already exists.
    pub fn overwrite(mut self) -> Self {
        self.model_builder = self.model_builder.overwrite();
        self
    }

    /// Sets [`StandardKeyMetadata`] for encrypting the file.
    pub fn key_metadata(mut self, key_metadata: StandardKeyMetadata) -> Self {
        self.model_builder = self.model_builder.key_metadata(key_metadata);
        self
    }

    /// Sets the Data Encryption Key used to encrypt the file.
    pub fn with_file_encryption_key(mut self, encryption_key: SecureKey) -> Self {
        self.model_builder = self.model_builder.with_file_encryption_key(encryption_key);
        self
    }

    /// Sets the AAD prefix used when encrypting the file.
    pub fn with_aad_prefix(mut self, aad_prefix: impl Into<Box<[u8]>>) -> Self {
        self.model_builder = self.model_builder.with_aad_prefix(aad_prefix);
        self
    }

    /// Validates configuration and builds the [`EqualityDeleteWriter`].
    pub async fn build(self) -> Result<EqualityDeleteWriter<D>> {
        let schema = self
            .schema
            .ok_or_else(|| invalid_data!("Schema must be set for EqualityDeleteWriteBuilder"))?;
        let equality_field_ids = self.equality_field_ids.ok_or_else(|| {
            invalid_data!("Equality delete field ids must be set for EqualityDeleteWriteBuilder")
        })?;
        validate_equality_field_types(&equality_field_ids, &schema)?;
        let metadata = resolve_partition_metadata(self.spec, self.partition, self.sort_order)?;
        let ids_str = equality_field_ids
            .iter()
            .map(i32::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let appender = self
            .model_builder
            .meta("delete-type", "equality")
            .meta("delete-field-ids", ids_str)
            .build()
            .await?;
        Ok(EqualityDeleteWriter {
            appender,
            metadata,
            equality_field_ids,
        })
    }
}

/// Single-file writer producing an Iceberg [`DataFile`] with [`DataContentType::EqualityDeletes`].
pub struct EqualityDeleteWriter<D: Send + 'static> {
    appender: Box<dyn DynFileAppender<Data = D>>,
    metadata: ContentMetadata,
    equality_field_ids: Vec<i32>,
}

impl<D: Send + 'static> fmt::Debug for EqualityDeleteWriter<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EqualityDeleteWriter")
            .finish_non_exhaustive()
    }
}

impl<D: Send + 'static> EqualityDeleteWriter<D> {
    /// Appends a batch or record of equality deletes.
    pub async fn write(&mut self, data: &D) -> Result<()> {
        self.appender.write(data).await
    }

    /// Number of rows written so far.
    pub fn current_row_num(&self) -> usize {
        self.appender.current_row_num()
    }

    /// Bytes buffered or flushed so far.
    pub fn current_written_size(&self) -> usize {
        self.appender.current_written_size()
    }

    /// Closes the file and returns the finalized equality-delete [`DataFile`].
    pub async fn close(self) -> Result<DataFile> {
        let mut builder = self.appender.close().await?;
        builder
            .content(DataContentType::EqualityDeletes)
            .equality_ids(Some(self.equality_field_ids))
            .partition(self.metadata.partition)
            .partition_spec_id(self.metadata.spec_id);
        if let Some(sort_order_id) = self.metadata.sort_order_id {
            builder.sort_order_id(sort_order_id);
        }
        builder
            .build()
            .map_err(|e| invalid_data!("Failed to build equality delete file: {e}"))
    }
}

/// Builder for creating a single-file [`PositionDeleteWriter`].
pub struct PositionDeleteWriteBuilder<D, S = ()> {
    model_builder: ModelWriteBuilder<D, S>,
    spec: Option<PartitionSpec>,
    partition: Option<Struct>,
}

impl<D, S> fmt::Debug for PositionDeleteWriteBuilder<D, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PositionDeleteWriteBuilder")
            .finish_non_exhaustive()
    }
}

impl<D, S> PositionDeleteWriteBuilder<D, S>
where
    D: Send + 'static,
    S: Send + Sync + 'static,
{
    pub(crate) fn new(model_builder: ModelWriteBuilder<D, S>) -> Self {
        Self {
            model_builder: model_builder
                .content(DataContentType::PositionDeletes)
                .schema(position_delete_schema()),
            spec: None,
            partition: None,
        }
    }

    /// Sets the partition spec for the output [`DataFile`].
    pub fn spec(mut self, spec: PartitionSpec) -> Self {
        self.spec = Some(spec);
        self
    }

    /// Sets the partition tuple for the output [`DataFile`].
    pub fn partition(mut self, partition: Struct) -> Self {
        self.partition = Some(partition);
        self
    }

    /// Sets a writer configuration property; unknown keys are ignored.
    pub fn set(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.model_builder = self.model_builder.set(key, value);
        self
    }

    /// Sets multiple writer configuration properties; unknown keys are ignored.
    pub fn set_all<I, K, V>(mut self, properties: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.model_builder = self.model_builder.set_all(properties);
        self
    }

    /// Sets a key-value entry in the created file's metadata.
    pub fn meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.model_builder = self.model_builder.meta(key, value);
        self
    }

    /// Sets multiple key-value entries in the created file's metadata.
    pub fn meta_all<I, K, V>(mut self, properties: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.model_builder = self.model_builder.meta_all(properties);
        self
    }

    /// Allows overwriting the target file if it already exists.
    pub fn overwrite(mut self) -> Self {
        self.model_builder = self.model_builder.overwrite();
        self
    }

    /// Sets [`StandardKeyMetadata`] for encrypting the file.
    pub fn key_metadata(mut self, key_metadata: StandardKeyMetadata) -> Self {
        self.model_builder = self.model_builder.key_metadata(key_metadata);
        self
    }

    /// Sets the Data Encryption Key used to encrypt the file.
    pub fn with_file_encryption_key(mut self, encryption_key: SecureKey) -> Self {
        self.model_builder = self.model_builder.with_file_encryption_key(encryption_key);
        self
    }

    /// Sets the AAD prefix used when encrypting the file.
    pub fn with_aad_prefix(mut self, aad_prefix: impl Into<Box<[u8]>>) -> Self {
        self.model_builder = self.model_builder.with_aad_prefix(aad_prefix);
        self
    }

    /// Validates configuration and builds the [`PositionDeleteWriter`].
    pub async fn build(self) -> Result<PositionDeleteWriter<D>> {
        let metadata = resolve_partition_metadata(self.spec, self.partition, None)?;
        let appender = self
            .model_builder
            .meta("delete-type", "position")
            .build()
            .await?;
        Ok(PositionDeleteWriter { appender, metadata })
    }
}

/// Single-file writer producing an Iceberg [`DataFile`] with [`DataContentType::PositionDeletes`].
pub struct PositionDeleteWriter<D: Send + 'static> {
    appender: Box<dyn DynFileAppender<Data = D>>,
    metadata: ContentMetadata,
}

impl<D: Send + 'static> fmt::Debug for PositionDeleteWriter<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PositionDeleteWriter")
            .finish_non_exhaustive()
    }
}

impl<D: Send + 'static> PositionDeleteWriter<D> {
    /// Appends a batch or record of `(file_path, pos)` deletes sorted by `(file_path, pos)`.
    pub async fn write(&mut self, data: &D) -> Result<()> {
        self.appender.write(data).await
    }

    /// Number of rows written so far.
    pub fn current_row_num(&self) -> usize {
        self.appender.current_row_num()
    }

    /// Bytes buffered or flushed so far.
    pub fn current_written_size(&self) -> usize {
        self.appender.current_written_size()
    }

    /// Closes the file and returns the finalized position-delete [`DataFile`].
    pub async fn close(self) -> Result<DataFile> {
        let mut builder = self.appender.close().await?;
        builder
            .content(DataContentType::PositionDeletes)
            .partition(self.metadata.partition)
            .partition_spec_id(self.metadata.spec_id);
        let mut data_file = builder
            .build()
            .map_err(|e| invalid_data!("Failed to build position delete file: {e}"))?;
        let referenced = match (
            data_file
                .lower_bounds()
                .get(&RESERVED_FIELD_ID_DELETE_FILE_PATH),
            data_file
                .upper_bounds()
                .get(&RESERVED_FIELD_ID_DELETE_FILE_PATH),
        ) {
            (Some(lower), Some(upper)) if lower == upper => match lower.literal() {
                PrimitiveLiteral::String(path) => Some(path.clone()),
                _ => None,
            },
            _ => None,
        };
        data_file.referenced_data_file = referenced;
        Ok(data_file)
    }
}

#[cfg(test)]
mod tests {
    use super::WriterBuilderContext;
    use crate::io::FileIO;

    #[test]
    fn output_file_requires_a_key_for_an_aad_prefix() -> crate::Result<()> {
        let io = FileIO::new_with_memory();
        let context = WriterBuilderContext::<()>::builder()
            .with_output_file(io.new_output("memory:///encrypted.orc")?)
            .with_aad_prefix(b"prefix".as_slice())
            .build();
        let err = context.into_output_file_with_key_metadata().unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::DataInvalid);
        Ok(())
    }
}

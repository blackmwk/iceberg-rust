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

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef as ArrowSchemaRef;

use super::FormatModelRegistry;
use crate::encryption::{EncryptionManager, SecureKey, StandardKeyMetadata};
use crate::error::invalid_data;
use crate::io::OutputFile;
use crate::metadata_columns::RESERVED_FIELD_ID_DELETE_FILE_PATH;
use crate::spec::{
    DEFAULT_PARTITION_SPEC_ID, DataContentType, DataFile, DataFileBuilder, DataFileFormat,
    PartitionSpec, PrimitiveLiteral, PrimitiveType, Schema, SchemaRef, SortOrder, Struct, Type,
};
use crate::writer::CurrentFileStatus;
use crate::writer::base_writer::equality_delete_writer::validate_equality_ids;
use crate::writer::base_writer::position_delete_writer::position_delete_schema;
use crate::writer::file_writer::{FileWriter, FileWriterBuilder};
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

/// Format-level single-file writer produced by [`ModelWriteBuilder::build`].
#[async_trait::async_trait]
pub trait FileAppender: Send + 'static {
    /// In-memory record or batch accepted by this appender.
    type Data: Send + 'static;

    /// Appends a batch or record to the open file.
    async fn write(&mut self, data: &Self::Data) -> Result<()>;

    /// Number of rows written to this file so far.
    fn current_row_num(&self) -> usize;

    /// Bytes buffered or flushed for this file so far.
    fn current_written_size(&self) -> usize;

    /// Flushes and closes the file, returning its physical metadata and statistics.
    async fn close(self: Box<Self>) -> Result<DataFileBuilder>;
}

/// Format-specific writer builder contract implemented by [`FormatModel`](super::FormatModel)s.
#[async_trait::async_trait]
pub trait FormatWriteBuilder: Send {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;

    /// Sets the Iceberg schema of the file to write.
    fn schema(&mut self, schema: SchemaRef);

    /// Sets the engine-specific schema representation accepted by the writer.
    fn engine_schema(&mut self, schema: Self::Schema);

    /// Sets the target Iceberg file content type.
    fn content(&mut self, content: DataContentType);

    /// Sets a format-specific writer configuration property. Unknown keys are ignored.
    fn set(&mut self, _key: String, _value: String) {}

    /// Sets a key-value entry in the created file's metadata header or footer.
    fn meta(&mut self, _key: String, _value: String) {}

    /// Allows overwriting the target file if it already exists.
    fn overwrite(&mut self);

    /// Sets [`StandardKeyMetadata`] for encrypting the file.
    fn key_metadata(&mut self, key_metadata: StandardKeyMetadata);

    /// Sets the Data Encryption Key used to encrypt the file.
    fn file_encryption_key(&mut self, encryption_key: SecureKey);

    /// Sets the AAD prefix used when encrypting the file.
    fn aad_prefix(&mut self, aad_prefix: Box<[u8]>);

    /// Validates configuration and opens a [`FileAppender`].
    async fn build(self: Box<Self>) -> Result<Box<dyn FileAppender<Data = Self::Data>>>;
}

/// Fluent builder for creating a format-specific [`FileAppender`].
pub struct ModelWriteBuilder<D, S = ()> {
    inner: Box<dyn FormatWriteBuilder<Data = D, Schema = S>>,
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
    /// Wraps a format-specific [`FormatWriteBuilder`] implementation.
    pub fn new(inner: Box<dyn FormatWriteBuilder<Data = D, Schema = S>>) -> Self {
        Self { inner }
    }

    /// Sets the Iceberg schema of the file to write.
    pub fn schema(mut self, schema: SchemaRef) -> Self {
        self.inner.schema(schema);
        self
    }

    /// Sets the engine-specific schema representation accepted by the writer.
    pub fn engine_schema(mut self, schema: S) -> Self {
        self.inner.engine_schema(schema);
        self
    }

    /// Sets the target Iceberg file content type.
    pub fn content(mut self, content: DataContentType) -> Self {
        self.inner.content(content);
        self
    }

    /// Sets a writer configuration property; unknown keys are ignored.
    pub fn set(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.inner.set(key.into(), value.into());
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
            self.inner.set(key.into(), value.into());
        }
        self
    }

    /// Sets a key-value entry in the created file's metadata.
    pub fn meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.inner.meta(key.into(), value.into());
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
            self.inner.meta(key.into(), value.into());
        }
        self
    }

    /// Allows overwriting the target file if it already exists.
    pub fn overwrite(mut self) -> Self {
        self.inner.overwrite();
        self
    }

    /// Sets [`StandardKeyMetadata`] for encrypting the file.
    pub fn key_metadata(mut self, key_metadata: StandardKeyMetadata) -> Self {
        self.inner.key_metadata(key_metadata);
        self
    }

    /// Sets the Data Encryption Key used to encrypt the file.
    pub fn with_file_encryption_key(mut self, encryption_key: SecureKey) -> Self {
        self.inner.file_encryption_key(encryption_key);
        self
    }

    /// Sets the AAD prefix used when encrypting the file.
    pub fn with_aad_prefix(mut self, aad_prefix: impl Into<Box<[u8]>>) -> Self {
        self.inner.aad_prefix(aad_prefix.into());
        self
    }

    /// Validates configuration and opens a [`FileAppender`].
    pub async fn build(self) -> Result<Box<dyn FileAppender<Data = D>>> {
        self.inner.build().await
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
    appender: Box<dyn FileAppender<Data = D>>,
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
    appender: Box<dyn FileAppender<Data = D>>,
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
    appender: Box<dyn FileAppender<Data = D>>,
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

/// [`FileWriterBuilder`] adapter backed by a [`FormatModelRegistry`] for Arrow [`RecordBatch`] writes.
#[derive(Clone, Debug)]
pub struct FormatFileWriterBuilder {
    registry: FormatModelRegistry,
    format: DataFileFormat,
    schema: SchemaRef,
    engine_schema: Option<ArrowSchemaRef>,
    content: DataContentType,
    properties: HashMap<String, String>,
    metadata: HashMap<String, String>,
    encryption_manager: Option<Arc<EncryptionManager>>,
    overwrite: bool,
}

impl FormatFileWriterBuilder {
    /// Creates a new [`FormatFileWriterBuilder`] using the default [`FormatModelRegistry`].
    pub fn new(format: DataFileFormat, schema: SchemaRef) -> Self {
        Self {
            registry: FormatModelRegistry::default_registry().clone(),
            format,
            schema,
            engine_schema: None,
            content: DataContentType::Data,
            properties: HashMap::new(),
            metadata: HashMap::new(),
            encryption_manager: None,
            overwrite: false,
        }
    }

    /// Overrides the [`FormatModelRegistry`] used to create writers.
    pub fn with_registry(mut self, registry: FormatModelRegistry) -> Self {
        self.registry = registry;
        self
    }

    /// Sets the Arrow schema accepted by the writer.
    pub fn with_engine_schema(mut self, engine_schema: ArrowSchemaRef) -> Self {
        self.engine_schema = Some(engine_schema);
        self
    }

    /// Sets the content type written by each file.
    pub fn with_content(mut self, content: DataContentType) -> Self {
        self.content = content;
        self
    }

    /// Sets a writer configuration property.
    pub fn with_property(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.properties.insert(key.into(), value.into());
        self
    }

    /// Sets multiple writer configuration properties.
    pub fn with_properties<I, K, V>(mut self, properties: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        for (k, v) in properties {
            self.properties.insert(k.into(), v.into());
        }
        self
    }

    /// Sets a file-level metadata entry.
    pub fn with_meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Sets the [`EncryptionManager`] used to generate per-file encryption keys.
    pub fn with_encryption_manager(mut self, encryption_manager: Arc<EncryptionManager>) -> Self {
        self.encryption_manager = Some(encryption_manager);
        self
    }

    /// Allows overwriting target files if they already exist.
    pub fn with_overwrite(mut self, overwrite: bool) -> Self {
        self.overwrite = overwrite;
        self
    }
}

impl FileWriterBuilder for FormatFileWriterBuilder {
    type R = FormatFileWriter;

    async fn build(&self, output_file: OutputFile) -> Result<Self::R> {
        let location = output_file.location().to_string();
        let mut builder = self
            .registry
            .write_builder::<RecordBatch, ArrowSchemaRef>(self.format, output_file)?
            .schema(self.schema.clone())
            .content(self.content)
            .set_all(
                self.properties
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.as_str())),
            )
            .meta_all(self.metadata.iter().map(|(k, v)| (k.as_str(), v.as_str())));
        if let Some(engine_schema) = &self.engine_schema {
            builder = builder.engine_schema(engine_schema.clone());
        }
        if let Some(encryption_manager) = &self.encryption_manager {
            builder = builder.key_metadata(encryption_manager.generate_key_metadata());
        }
        if self.overwrite {
            builder = builder.overwrite();
        }
        Ok(FormatFileWriter {
            location,
            pending_builder: Some(builder),
            appender: None,
        })
    }
}

/// [`FileWriter`] created by [`FormatFileWriterBuilder`].
pub struct FormatFileWriter {
    location: String,
    pending_builder: Option<ModelWriteBuilder<RecordBatch, ArrowSchemaRef>>,
    appender: Option<Box<dyn FileAppender<Data = RecordBatch>>>,
}

impl fmt::Debug for FormatFileWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FormatFileWriter")
            .field("location", &self.location)
            .finish_non_exhaustive()
    }
}

impl FileWriter for FormatFileWriter {
    async fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        if self.appender.is_none()
            && let Some(builder) = self.pending_builder.take()
        {
            self.appender = Some(builder.build().await?);
        }
        if let Some(appender) = self.appender.as_mut() {
            appender.write(batch).await
        } else {
            Ok(())
        }
    }

    async fn close(mut self) -> Result<Vec<DataFileBuilder>> {
        match self.appender.take() {
            Some(appender) if appender.current_row_num() > 0 => Ok(vec![appender.close().await?]),
            _ => Ok(vec![]),
        }
    }
}

impl CurrentFileStatus for FormatFileWriter {
    fn current_file_path(&self) -> String {
        self.location.clone()
    }

    fn current_row_num(&self) -> usize {
        self.appender.as_ref().map_or(0, |a| a.current_row_num())
    }

    fn current_written_size(&self) -> usize {
        self.appender
            .as_ref()
            .map_or(0, |a| a.current_written_size())
    }
}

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

use std::fmt;
use std::sync::Arc;

use super::content::ModelFileOpener;
use super::{
    ContentMetadata, ContentWriter, ContentWriterBuilder, ContentWriterConfig, FileAppender,
    ModelAppender, ModelWriteBuilder, RollingFileAppender, resolve_partition_metadata,
};
use crate::Result;
use crate::encryption::{SecureKey, StandardKeyMetadata};
use crate::error::invalid_data;
use crate::spec::{
    DataContentType, DataFile, DataFileBuilder, PartitionKey, PartitionSpec, PrimitiveType, Schema,
    SchemaRef, SortOrder, Struct, Type,
};
use crate::writer::base_writer::equality_delete_writer::validate_equality_ids;
use crate::writer::file_writer::location_generator::{
    DefaultFileNameGenerator, DefaultLocationGenerator, FileNameGenerator, LocationGenerator,
};

/// Configures a single equality delete file.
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

    /// Opens a single equality delete file and returns its [`DataFile`] on close.
    pub async fn build(
        self,
    ) -> Result<impl FileAppender<Data = D, Output = DataFile> + fmt::Debug> {
        let schema = self
            .schema
            .ok_or_else(|| invalid_data!("Schema must be set for EqualityDeleteWriteBuilder"))?;
        let equality_field_ids = self.equality_field_ids.ok_or_else(|| {
            invalid_data!("Equality delete field ids must be set for EqualityDeleteWriteBuilder")
        })?;
        validate_equality_field_types(&equality_field_ids, &schema)?;
        let metadata = resolve_partition_metadata(
            self.spec.as_ref(),
            self.partition,
            self.sort_order.as_ref(),
        )?;
        self.model_builder
            .meta_all(delete_metadata(&equality_field_ids))
            .build_file(move |builder| build_delete_file(&metadata, &equality_field_ids, builder))
            .await
    }
}

fn delete_metadata(ids: &[i32]) -> [(String, String); 2] {
    let ids = ids
        .iter()
        .map(i32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    [
        ("delete-type".into(), "equality".into()),
        ("delete-field-ids".into(), ids),
    ]
}

fn build_delete_file(
    metadata: &ContentMetadata,
    equality_ids: &[i32],
    mut builder: DataFileBuilder,
) -> Result<DataFile> {
    builder.equality_ids(Some(equality_ids.to_vec()));
    metadata.build(builder, DataContentType::EqualityDeletes)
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

/// Builds an equality delete writer for each requested partition.
pub struct EqualityDeleteWriterBuilder<
    D,
    S = (),
    L = DefaultLocationGenerator,
    N = DefaultFileNameGenerator,
> {
    config: Arc<ContentWriterConfig<D, S, L, N>>,
    schema: SchemaRef,
    sort_order: Option<SortOrder>,
    equality_ids: Vec<i32>,
}

impl<D, S, L, N> EqualityDeleteWriterBuilder<D, S, L, N> {
    /// Configures equality delete files for this write.
    pub fn new(
        mut config: ContentWriterConfig<D, S, L, N>,
        schema: SchemaRef,
        equality_ids: impl IntoIterator<Item = i32>,
    ) -> Self {
        let equality_ids = equality_ids.into_iter().collect::<Vec<_>>();
        config.metadata.extend(delete_metadata(&equality_ids));
        Self {
            config: Arc::new(config),
            schema,
            sort_order: None,
            equality_ids,
        }
    }

    /// Records the sort order on each completed file.
    pub fn sort_order(mut self, sort_order: SortOrder) -> Self {
        self.sort_order = Some(sort_order);
        self
    }
}

impl<D, S, L, N> ContentWriterBuilder for EqualityDeleteWriterBuilder<D, S, L, N>
where
    D: Send + Sync + 'static,
    S: Send + Sync + 'static,
    L: LocationGenerator,
    N: FileNameGenerator,
{
    type Writer =
        EqualityDeleteWriter<RollingFileAppender<ModelAppender<D>, ModelFileOpener<D, S, L, N>>>;

    async fn build(&self, partition: Option<PartitionKey>) -> Result<Self::Writer> {
        let metadata =
            ContentMetadata::for_partition(partition.as_ref(), self.sort_order.as_ref())?;
        validate_equality_field_types(&self.equality_ids, &self.schema)?;
        Ok(EqualityDeleteWriter {
            appender: self.config.rolling(
                partition,
                self.schema.clone(),
                DataContentType::EqualityDeletes,
            ),
            metadata,
            equality_ids: self.equality_ids.clone(),
        })
    }
}

/// Writes equality delete files for one partition.
pub struct EqualityDeleteWriter<A: FileAppender<Output = Vec<DataFileBuilder>>> {
    appender: A,
    metadata: ContentMetadata,
    equality_ids: Vec<i32>,
}

impl<A: FileAppender<Output = Vec<DataFileBuilder>>> ContentWriter for EqualityDeleteWriter<A> {
    type Data = A::Data;

    fn write<'a>(&'a mut self, data: &'a A::Data) -> impl Future<Output = Result<()>> + Send {
        self.appender.write(data)
    }

    async fn close(self) -> Result<Vec<DataFile>> {
        self.appender
            .close()
            .await?
            .into_iter()
            .map(|builder| build_delete_file(&self.metadata, &self.equality_ids, builder))
            .collect()
    }
}

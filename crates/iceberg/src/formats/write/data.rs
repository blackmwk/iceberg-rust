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
    DataContentType, DataFile, DataFileBuilder, PartitionKey, PartitionSpec, SchemaRef, SortOrder,
    Struct,
};
use crate::writer::file_writer::location_generator::{
    DefaultFileNameGenerator, DefaultLocationGenerator, FileNameGenerator, LocationGenerator,
};

/// Configures a single data file.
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

    /// Opens a single data file and returns its [`DataFile`] on close.
    pub async fn build(
        self,
    ) -> Result<impl FileAppender<Data = D, Output = DataFile> + fmt::Debug> {
        if self.schema.is_none() {
            return Err(invalid_data!("Schema must be set for DataWriteBuilder"));
        }
        let metadata = resolve_partition_metadata(
            self.spec.as_ref(),
            self.partition,
            self.sort_order.as_ref(),
        )?;
        self.model_builder
            .build_file(move |builder| metadata.build(builder, DataContentType::Data))
            .await
    }
}

/// Builds a data writer for each requested partition.
pub struct DataWriterBuilder<D, S = (), L = DefaultLocationGenerator, N = DefaultFileNameGenerator>
{
    config: Arc<ContentWriterConfig<D, S, L, N>>,
    schema: SchemaRef,
    sort_order: Option<SortOrder>,
}

impl<D, S, L, N> DataWriterBuilder<D, S, L, N> {
    /// Configures data files for this write.
    pub fn new(config: ContentWriterConfig<D, S, L, N>, schema: SchemaRef) -> Self {
        Self {
            config: Arc::new(config),
            schema,
            sort_order: None,
        }
    }

    /// Records the sort order on each completed file.
    pub fn sort_order(mut self, sort_order: SortOrder) -> Self {
        self.sort_order = Some(sort_order);
        self
    }
}

impl<D, S, L, N> ContentWriterBuilder for DataWriterBuilder<D, S, L, N>
where
    D: Send + Sync + 'static,
    S: Send + Sync + 'static,
    L: LocationGenerator,
    N: FileNameGenerator,
{
    type Writer = DataWriter<RollingFileAppender<ModelAppender<D>, ModelFileOpener<D, S, L, N>>>;

    async fn build(&self, partition: Option<PartitionKey>) -> Result<Self::Writer> {
        let metadata =
            ContentMetadata::for_partition(partition.as_ref(), self.sort_order.as_ref())?;
        Ok(DataWriter {
            appender: self
                .config
                .rolling(partition, self.schema.clone(), DataContentType::Data),
            metadata,
        })
    }
}

/// Writes data files for one partition.
pub struct DataWriter<A: FileAppender<Output = Vec<DataFileBuilder>>> {
    appender: A,
    metadata: ContentMetadata,
}

impl<A: FileAppender<Output = Vec<DataFileBuilder>>> ContentWriter for DataWriter<A> {
    type Data = A::Data;

    fn write<'a>(&'a mut self, data: &'a A::Data) -> impl Future<Output = Result<()>> + Send {
        self.appender.write(data)
    }

    async fn close(self) -> Result<Vec<DataFile>> {
        self.appender
            .close()
            .await?
            .into_iter()
            .map(|builder| self.metadata.build(builder, DataContentType::Data))
            .collect()
    }
}

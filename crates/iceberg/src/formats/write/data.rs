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

use super::content::validate_key;
use super::rolling::RollingFiles;
use super::{
    ContentMetadata, ContentWriter, ContentWriterBuilder, ContentWriterConfig, DynFileAppender,
    FileAppender, ModelWriteBuilder, resolve_partition_metadata,
};
use crate::Result;
use crate::encryption::{SecureKey, StandardKeyMetadata};
use crate::error::invalid_data;
use crate::spec::{
    DataContentType, DataFile, PartitionKey, PartitionSpec, SchemaRef, SortOrder, Struct,
};

/// Builder for creating a single-file [`DataFileAppender`].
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

    /// Validates configuration and builds the [`DataFileAppender`].
    pub async fn build(self) -> Result<DataFileAppender<D>> {
        if self.schema.is_none() {
            return Err(invalid_data!("Schema must be set for DataWriteBuilder"));
        }
        let metadata = resolve_partition_metadata(self.spec, self.partition, self.sort_order)?;
        let appender = self.model_builder.build().await?;
        Ok(DataFileAppender { appender, metadata })
    }
}

/// Single-file writer producing an Iceberg [`DataFile`] with [`DataContentType::Data`].
pub struct DataFileAppender<D: Send + 'static> {
    appender: Box<dyn DynFileAppender<Data = D>>,
    metadata: ContentMetadata,
}

impl<D: Send + 'static> fmt::Debug for DataFileAppender<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DataFileAppender").finish_non_exhaustive()
    }
}

impl<D: Send + 'static> FileAppender for DataFileAppender<D> {
    type Data = D;
    type Output = DataFile;

    /// Appends a batch or record to the data file.
    fn write<'a>(&'a mut self, data: &'a D) -> impl Future<Output = Result<()>> + Send {
        self.appender.write(data)
    }

    /// Number of rows written so far.
    fn current_row_num(&self) -> usize {
        self.appender.current_row_num()
    }

    /// Bytes buffered or flushed so far.
    fn current_written_size(&self) -> usize {
        self.appender.current_written_size()
    }

    /// Closes the file and returns the finalized [`DataFile`].
    async fn close(self) -> Result<DataFile> {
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

/// Builds a data writer for each requested partition.
pub struct DataWriterBuilder<D, S = ()> {
    config: Arc<ContentWriterConfig<D, S>>,
    schema: SchemaRef,
    sort_order: Option<SortOrder>,
}

impl<D, S> DataWriterBuilder<D, S> {
    /// Configures data files for this write.
    pub fn new(config: ContentWriterConfig<D, S>, schema: SchemaRef) -> Self {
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

impl<D: Send + Sync + 'static, S: Send + Sync + 'static> ContentWriterBuilder
    for DataWriterBuilder<D, S>
{
    type Writer = DataWriter<D, S>;

    async fn build(&self, partition: Option<PartitionKey>) -> Result<Self::Writer> {
        validate_key(partition.as_ref())?;
        Ok(DataWriter {
            config: self.config.clone(),
            schema: self.schema.clone(),
            sort_order: self.sort_order.clone(),
            partition,
            files: RollingFiles::new(self.config.target_bytes),
        })
    }
}

/// Writes data files for one partition.
pub struct DataWriter<D: Send + 'static, S = ()> {
    config: Arc<ContentWriterConfig<D, S>>,
    schema: SchemaRef,
    sort_order: Option<SortOrder>,
    partition: Option<PartitionKey>,
    files: RollingFiles<DataFileAppender<D>>,
}

impl<D: Send + Sync + 'static, S: Send + Sync + 'static> ContentWriter for DataWriter<D, S> {
    type Data = D;

    async fn write(&mut self, data: &D) -> Result<()> {
        self.files
            .write(data, || async {
                let model = self.config.next_file(self.partition.as_ref())?;
                let mut builder = DataWriteBuilder::new(model).schema(self.schema.clone());
                if let Some(key) = &self.partition {
                    builder = builder
                        .spec(key.spec().clone())
                        .partition(key.data().clone());
                }
                if let Some(order) = &self.sort_order {
                    builder = builder.sort_order(order.clone());
                }
                builder.build().await
            })
            .await
    }

    async fn close(self) -> Result<Vec<DataFile>> {
        self.files.close().await
    }
}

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

use super::{
    ContentMetadata, DynFileAppender, FileAppender, ModelWriteBuilder, resolve_partition_metadata,
};
use crate::Result;
use crate::encryption::{SecureKey, StandardKeyMetadata};
use crate::error::invalid_data;
use crate::spec::{
    DataContentType, DataFile, PartitionKey, PartitionSpec, SchemaRef, SortOrder, Struct,
};
use crate::writer::IcebergWriterBuilder;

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

    /// Creates a rolling writer builder for fanout or clustered writes.
    ///
    /// `next` receives the partition key (or `None` for unpartitioned writes)
    /// and supplies a fresh builder with a distinct path for each file.
    /// The routing key overrides the builder's partition spec and values.
    pub fn partitioned(
        target_bytes: usize,
        next: impl Fn(Option<&PartitionKey>) -> Result<Self> + Send + Sync + 'static,
    ) -> impl IcebergWriterBuilder<D>
    where
        D: Sync,
    {
        super::partitioned::builder(target_bytes, next, |builder, key| {
            match key {
                Some(key) => builder
                    .spec(key.spec().clone())
                    .partition(key.data().clone()),
                None => builder,
            }
            .build()
        })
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

impl<D: Send + 'static> FileAppender for DataWriter<D> {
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

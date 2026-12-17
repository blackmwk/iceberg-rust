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
use crate::metadata_columns::RESERVED_FIELD_ID_DELETE_FILE_PATH;
use crate::spec::{
    DataContentType, DataFile, PartitionKey, PartitionSpec, PrimitiveLiteral, Struct,
};
use crate::writer::base_writer::position_delete_writer::position_delete_schema;

/// Builder for creating a single-file [`PositionDeleteFileAppender`].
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

    /// Validates configuration and builds the [`PositionDeleteFileAppender`].
    pub async fn build(self) -> Result<PositionDeleteFileAppender<D>> {
        let metadata = resolve_partition_metadata(self.spec, self.partition, None)?;
        let appender = self
            .model_builder
            .meta("delete-type", "position")
            .build()
            .await?;
        Ok(PositionDeleteFileAppender { appender, metadata })
    }
}

/// Single-file writer producing an Iceberg [`DataFile`] with [`DataContentType::PositionDeletes`].
pub struct PositionDeleteFileAppender<D: Send + 'static> {
    appender: Box<dyn DynFileAppender<Data = D>>,
    metadata: ContentMetadata,
}

impl<D: Send + 'static> fmt::Debug for PositionDeleteFileAppender<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PositionDeleteFileAppender")
            .finish_non_exhaustive()
    }
}

impl<D: Send + 'static> FileAppender for PositionDeleteFileAppender<D> {
    type Data = D;
    type Output = DataFile;

    /// Appends a batch or record of `(file_path, pos)` deletes sorted by `(file_path, pos)`.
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

    /// Closes the file and returns the finalized position-delete [`DataFile`].
    async fn close(self) -> Result<DataFile> {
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

/// Builds a position delete writer for each requested partition.
pub struct PositionDeleteWriterBuilder<D, S = ()> {
    config: Arc<ContentWriterConfig<D, S>>,
}

impl<D, S> PositionDeleteWriterBuilder<D, S> {
    /// Configures position delete files for this write.
    pub fn new(config: ContentWriterConfig<D, S>) -> Self {
        Self {
            config: Arc::new(config),
        }
    }
}

impl<D: Send + Sync + 'static, S: Send + Sync + 'static> ContentWriterBuilder
    for PositionDeleteWriterBuilder<D, S>
{
    type Writer = PositionDeleteWriter<D, S>;

    async fn build(&self, partition: Option<PartitionKey>) -> Result<Self::Writer> {
        validate_key(partition.as_ref())?;
        Ok(PositionDeleteWriter {
            config: self.config.clone(),
            partition,
            files: RollingFiles::new(self.config.target_bytes),
        })
    }
}

/// Writes position delete files for one partition.
pub struct PositionDeleteWriter<D: Send + 'static, S = ()> {
    config: Arc<ContentWriterConfig<D, S>>,
    partition: Option<PartitionKey>,
    files: RollingFiles<PositionDeleteFileAppender<D>>,
}

impl<D: Send + Sync + 'static, S: Send + Sync + 'static> ContentWriter
    for PositionDeleteWriter<D, S>
{
    type Data = D;

    async fn write(&mut self, data: &D) -> Result<()> {
        self.files
            .write(data, || async {
                let model = self.config.next_file(self.partition.as_ref())?;
                let mut builder = PositionDeleteWriteBuilder::new(model);
                if let Some(key) = &self.partition {
                    builder = builder
                        .spec(key.spec().clone())
                        .partition(key.data().clone());
                }
                builder.build().await
            })
            .await
    }

    async fn close(self) -> Result<Vec<DataFile>> {
        self.files.close().await
    }
}

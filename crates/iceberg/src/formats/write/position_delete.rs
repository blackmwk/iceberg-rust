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
use crate::metadata_columns::RESERVED_FIELD_ID_DELETE_FILE_PATH;
use crate::spec::{
    DataContentType, DataFile, DataFileBuilder, PartitionKey, PartitionSpec, PrimitiveLiteral,
    Struct,
};
use crate::writer::base_writer::position_delete_writer::position_delete_schema;
use crate::writer::file_writer::location_generator::{
    DefaultFileNameGenerator, DefaultLocationGenerator, FileNameGenerator, LocationGenerator,
};

/// Configures a single position delete file.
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

    /// Opens a single position delete file and returns its [`DataFile`] on close.
    pub async fn build(
        self,
    ) -> Result<impl FileAppender<Data = D, Output = DataFile> + fmt::Debug> {
        let metadata = resolve_partition_metadata(self.spec.as_ref(), self.partition, None)?;
        self.model_builder
            .meta("delete-type", "position")
            .build_file(move |builder| build_delete_file(&metadata, builder))
            .await
    }
}

fn build_delete_file(metadata: &ContentMetadata, builder: DataFileBuilder) -> Result<DataFile> {
    let mut data_file = metadata.build(builder, DataContentType::PositionDeletes)?;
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

/// Builds a position delete writer for each requested partition.
pub struct PositionDeleteWriterBuilder<
    D,
    S = (),
    L = DefaultLocationGenerator,
    N = DefaultFileNameGenerator,
> {
    config: Arc<ContentWriterConfig<D, S, L, N>>,
}

impl<D, S, L, N> PositionDeleteWriterBuilder<D, S, L, N> {
    /// Configures position delete files for this write.
    pub fn new(mut config: ContentWriterConfig<D, S, L, N>) -> Self {
        config
            .metadata
            .insert("delete-type".into(), "position".into());
        Self {
            config: Arc::new(config),
        }
    }
}

impl<D, S, L, N> ContentWriterBuilder for PositionDeleteWriterBuilder<D, S, L, N>
where
    D: Send + Sync + 'static,
    S: Send + Sync + 'static,
    L: LocationGenerator,
    N: FileNameGenerator,
{
    type Writer =
        PositionDeleteWriter<RollingFileAppender<ModelAppender<D>, ModelFileOpener<D, S, L, N>>>;

    async fn build(&self, partition: Option<PartitionKey>) -> Result<Self::Writer> {
        let metadata = ContentMetadata::for_partition(partition.as_ref(), None)?;
        Ok(PositionDeleteWriter {
            appender: self.config.rolling(
                partition,
                position_delete_schema(),
                DataContentType::PositionDeletes,
            ),
            metadata,
        })
    }
}

/// Writes position delete files for one partition.
pub struct PositionDeleteWriter<A: FileAppender<Output = Vec<DataFileBuilder>>> {
    appender: A,
    metadata: ContentMetadata,
}

impl<A: FileAppender<Output = Vec<DataFileBuilder>>> ContentWriter for PositionDeleteWriter<A> {
    type Data = A::Data;

    fn write<'a>(&'a mut self, data: &'a A::Data) -> impl Future<Output = Result<()>> + Send {
        self.appender.write(data)
    }

    async fn close(self) -> Result<Vec<DataFile>> {
        self.appender
            .close()
            .await?
            .into_iter()
            .map(|builder| build_delete_file(&self.metadata, builder))
            .collect()
    }
}

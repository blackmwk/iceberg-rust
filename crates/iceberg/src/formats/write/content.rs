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
use std::sync::Arc;

use super::rolling::OpenFile;
use super::{DynFormatModelRef, ModelAppender, ModelWriteBuilder, RollingFileAppender};
use crate::Result;
use crate::encryption::{AesKeySize, StandardKeyMetadata};
use crate::io::FileIO;
use crate::spec::{DataContentType, DataFile, PartitionKey, SchemaRef, TableProperties};
use crate::writer::file_writer::location_generator::{
    DefaultFileNameGenerator, DefaultLocationGenerator, FileNameGenerator, LocationGenerator,
};

/// Writes the data or deletes for a single partition.
pub trait ContentWriter: Send {
    /// The engine's record or batch type.
    type Data: Send + 'static;

    /// Writes a record or batch into this partition.
    fn write<'a>(&'a mut self, data: &'a Self::Data) -> impl Future<Output = Result<()>> + Send;

    /// Finishes the partition and returns all its files in creation order.
    fn close(self) -> impl Future<Output = Result<Vec<DataFile>>> + Send;
}

/// Creates independent content writers from reusable configuration.
pub trait ContentWriterBuilder: Send + Sync {
    /// The writer created for each partition.
    type Writer: ContentWriter;

    /// Opens a partition writer, or an unpartitioned writer for `None`.
    fn build(
        &self,
        partition: Option<PartitionKey>,
    ) -> impl Future<Output = Result<Self::Writer>> + Send;
}

struct FilePaths<L, N> {
    location_generator: L,
    file_name_generator: N,
}

impl<L: LocationGenerator, N: FileNameGenerator> FilePaths<L, N> {
    fn next(&self, key: Option<&PartitionKey>) -> String {
        let name = self.file_name_generator.generate_file_name();
        self.location_generator.generate_location(key, &name)
    }
}

/// Settings shared by all partitions and files of one write.
pub struct ContentWriterConfig<
    D,
    S = (),
    L = DefaultLocationGenerator,
    N = DefaultFileNameGenerator,
> {
    model: DynFormatModelRef<D, S>,
    io: FileIO,
    paths: FilePaths<L, N>,
    target_bytes: usize,
    properties: HashMap<String, String>,
    pub(super) metadata: HashMap<String, String>,
    encryption: Option<AesKeySize>,
}

impl<D, S, L, N> ContentWriterConfig<D, S, L, N>
where
    D: Send + 'static,
    S: Send + Sync + 'static,
    L: LocationGenerator,
    N: FileNameGenerator,
{
    /// Configures file generation for a registered model with one name sequence across partitions.
    pub fn new(
        model: DynFormatModelRef<D, S>,
        io: FileIO,
        location_generator: L,
        file_name_generator: N,
    ) -> Self {
        Self {
            model,
            io,
            paths: FilePaths {
                location_generator,
                file_name_generator,
            },
            target_bytes: TableProperties::PROPERTY_WRITE_TARGET_FILE_SIZE_BYTES_DEFAULT,
            properties: HashMap::new(),
            metadata: HashMap::new(),
            encryption: None,
        }
    }

    /// Rolls each partition independently after a whole record or batch reaches the target.
    pub fn target_file_size(mut self, bytes: usize) -> Self {
        self.target_bytes = bytes;
        self
    }

    /// Sets format properties for every file.
    pub fn properties(mut self, properties: HashMap<String, String>) -> Self {
        self.properties = properties;
        self
    }

    /// Sets header or footer entries for every file.
    pub fn metadata(mut self, metadata: HashMap<String, String>) -> Self {
        self.metadata = metadata;
        self
    }

    /// Generates a fresh encryption key and AAD prefix for each file.
    pub fn encryption(mut self, size: AesKeySize) -> Self {
        self.encryption = Some(size);
        self
    }

    pub(super) fn rolling(
        self: &Arc<Self>,
        partition: Option<PartitionKey>,
        schema: SchemaRef,
        content: DataContentType,
    ) -> RollingFileAppender<ModelAppender<D>, ModelFileOpener<D, S, L, N>> {
        RollingFileAppender::new(self.target_bytes, ModelFileOpener {
            config: self.clone(),
            partition,
            schema,
            content,
        })
    }
}

/// Opens a fresh physical file with the partition's schema and content settings.
pub struct ModelFileOpener<D, S, L, N> {
    config: Arc<ContentWriterConfig<D, S, L, N>>,
    partition: Option<PartitionKey>,
    schema: SchemaRef,
    content: DataContentType,
}

impl<D, S, L, N> OpenFile<ModelAppender<D>> for ModelFileOpener<D, S, L, N>
where
    D: Send + 'static,
    S: Send + Sync + 'static,
    L: LocationGenerator,
    N: FileNameGenerator,
{
    async fn open(&mut self) -> Result<ModelAppender<D>> {
        let config = &self.config;
        let path = config.paths.next(self.partition.as_ref());
        let output = config.io.new_output(path)?;
        let mut builder = ModelWriteBuilder::new(config.model.clone(), output)
            .schema(self.schema.clone())
            .content(self.content)
            .set_all(&config.properties)
            .meta_all(&config.metadata);
        if let Some(size) = config.encryption {
            builder = builder.key_metadata(StandardKeyMetadata::generate(size));
        }
        builder.build().await.map(ModelAppender)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::ErrorKind;
    use crate::formats::test_utils::{CustomEngineSchema, CustomFormatModel, CustomRow};
    use crate::formats::{
        DataWriterBuilder, EqualityDeleteWriterBuilder, FileAppender, FormatModelRegistry,
    };
    use crate::spec::{DataFileBuilder, DataFileFormat, Literal, PartitionSpec, Schema, Struct};

    fn config(io: &FileIO) -> Result<ContentWriterConfig<CustomRow, CustomEngineSchema>> {
        let registry = FormatModelRegistry::new();
        registry.register(CustomFormatModel)?;
        Ok(ContentWriterConfig::new(
            registry.model(DataFileFormat::Orc)?,
            io.clone(),
            DefaultLocationGenerator::with_data_location("memory:///data".into()),
            DefaultFileNameGenerator::new("part".into(), None, DataFileFormat::Orc),
        ))
    }

    #[tokio::test]
    async fn rolling_returns_builders_for_full_and_partial_files_in_order() -> Result<()> {
        let io = FileIO::new_with_memory();
        let config = Arc::new(config(&io)?.target_file_size(16));
        let schema = Arc::new(Schema::builder().build()?);
        let mut appender: RollingFileAppender<_, _> =
            config.rolling(None, schema, DataContentType::Data);
        for value in [10, 20, 30] {
            appender.write(&CustomRow(value)).await?;
        }

        let builders: Vec<DataFileBuilder> = appender.close().await?;
        let files: Vec<_> = builders.iter().map(|b| b.build().unwrap()).collect();
        let actual: Vec<_> = files
            .iter()
            .map(|f| (f.file_path(), f.record_count()))
            .collect();
        assert_eq!(actual, [
            ("memory:///data/part-00000.orc", 2),
            ("memory:///data/part-00001.orc", 1),
        ]);
        Ok(())
    }

    #[tokio::test]
    async fn builder_reuses_configuration_and_only_opens_files_on_write() -> Result<()> {
        let io = FileIO::new_with_memory();
        let schema = Arc::new(Schema::builder().build()?);
        let spec = PartitionSpec::builder(schema.clone())
            .with_spec_id(3)
            .build()?;
        let key = PartitionKey::new(spec, schema.clone(), Struct::empty());
        let builder = DataWriterBuilder::new(config(&io)?.target_file_size(8), schema);
        assert!(builder.build(None).await?.close().await?.is_empty());
        let mut first = builder.build(Some(key)).await?;
        let mut second = builder.build(None).await?;
        first.write(&CustomRow(10)).await?;
        second.write(&CustomRow(20)).await?;
        first.write(&CustomRow(30)).await?;
        let mut files = first.close().await?;
        files.extend(second.close().await?);
        let actual: Vec<_> = files
            .iter()
            .map(|file| (file.partition_spec_id, file.file_path()))
            .collect();
        assert_eq!(actual, [
            (3, "memory:///data/part-00000.orc"),
            (3, "memory:///data/part-00002.orc"),
            (0, "memory:///data/part-00001.orc"),
        ]);
        Ok(())
    }

    #[tokio::test]
    async fn invalid_partition_and_equality_ids_fail_at_build_time() -> Result<()> {
        let io = FileIO::new_with_memory();
        let schema = Arc::new(Schema::builder().build()?);
        let spec = PartitionSpec::builder(schema.clone()).build()?;
        let key = PartitionKey::new(
            spec,
            schema.clone(),
            Struct::from_iter([Some(Literal::int(1))]),
        );
        let data = DataWriterBuilder::new(config(&io)?, schema.clone());
        let err = data.build(Some(key)).await.err().unwrap();
        assert_eq!(err.kind(), ErrorKind::DataInvalid);
        let eq = EqualityDeleteWriterBuilder::new(config(&io)?, schema, []);
        let err = eq.build(None).await.err().unwrap();
        assert_eq!(err.kind(), ErrorKind::DataInvalid);
        Ok(())
    }
}

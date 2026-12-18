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

use super::rolling::RollingFiles;
use super::{DynFormatModelRef, FileAppender, ModelAppender, ModelWriteBuilder};
use crate::Result;
use crate::encryption::{AesKeySize, StandardKeyMetadata};
use crate::io::FileIO;
use crate::spec::{
    DataContentType, DataFile, DataFileBuilder, PartitionKey, SchemaRef, TableProperties,
};
use crate::writer::file_writer::location_generator::{FileNameGenerator, LocationGenerator};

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

trait FilePaths: Send + Sync {
    fn next(&self, key: Option<&PartitionKey>) -> String;
}

impl<L: LocationGenerator, N: FileNameGenerator> FilePaths for (L, N) {
    fn next(&self, key: Option<&PartitionKey>) -> String {
        self.0.generate_location(key, &self.1.generate_file_name())
    }
}

/// Settings shared by all partitions and files of one write.
pub struct ContentWriterConfig<D, S = ()> {
    model: DynFormatModelRef<D, S>,
    io: FileIO,
    paths: Box<dyn FilePaths>,
    target_bytes: usize,
    properties: HashMap<String, String>,
    pub(super) metadata: HashMap<String, String>,
    encryption: Option<AesKeySize>,
}

impl<D: Send + 'static, S: Send + Sync + 'static> ContentWriterConfig<D, S> {
    /// Configures file generation for a registered model with one name sequence across partitions.
    pub fn new(
        model: DynFormatModelRef<D, S>,
        io: FileIO,
        locations: impl LocationGenerator,
        names: impl FileNameGenerator,
    ) -> Self {
        Self {
            model,
            io,
            paths: Box::new((locations, names)),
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
    ) -> PartitionAppender<D, S> {
        PartitionAppender {
            config: self.clone(),
            partition,
            schema,
            content,
            files: RollingFiles::new(self.target_bytes),
        }
    }

    fn next_file(&self, key: Option<&PartitionKey>) -> Result<ModelWriteBuilder<D, S>> {
        let output = self.io.new_output(self.paths.next(key))?;
        let mut builder = ModelWriteBuilder::new(self.model.clone(), output)
            .set_all(&self.properties)
            .meta_all(&self.metadata);
        if let Some(size) = self.encryption {
            builder = builder.key_metadata(StandardKeyMetadata::generate(size));
        }
        Ok(builder)
    }
}

/// Rolls physical files for a single partition using a registered model.
pub struct PartitionAppender<D: Send + 'static, S = ()> {
    config: Arc<ContentWriterConfig<D, S>>,
    partition: Option<PartitionKey>,
    schema: SchemaRef,
    content: DataContentType,
    files: RollingFiles<ModelAppender<D>>,
}

impl<D: Send + Sync + 'static, S: Send + Sync + 'static> FileAppender for PartitionAppender<D, S> {
    type Data = D;
    type Output = Vec<DataFileBuilder>;

    async fn write(&mut self, data: &D) -> Result<()> {
        self.files
            .write(data, || async {
                let appender = self
                    .config
                    .next_file(self.partition.as_ref())?
                    .schema(self.schema.clone())
                    .content(self.content)
                    .build()
                    .await?;
                Ok(ModelAppender(appender))
            })
            .await
    }

    fn current_row_num(&self) -> usize {
        self.files.current_row_num()
    }

    fn current_written_size(&self) -> usize {
        self.files.current_written_size()
    }

    async fn close(self) -> Result<Self::Output> {
        self.files.close().await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::ErrorKind;
    use crate::formats::test_utils::{CustomEngineSchema, CustomFormatModel, CustomRow};
    use crate::formats::{DataWriterBuilder, EqualityDeleteWriterBuilder, FormatModelRegistry};
    use crate::spec::{DataFileFormat, Literal, PartitionSpec, Schema, Struct};
    use crate::writer::file_writer::location_generator::{
        DefaultFileNameGenerator, DefaultLocationGenerator,
    };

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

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

use std::sync::Arc;

use super::{AppenderBuilderContext, FileAppender, FileAppenderBuilder};
use crate::Result;
use crate::encryption::{AesKeySize, StandardKeyMetadata};
use crate::spec::{DataFileBuilder, PartitionKey};
use crate::writer::file_writer::location_generator::{FileNameGenerator, LocationGenerator};

pub(super) struct FilePaths<L, N> {
    location_generator: L,
    file_name_generator: N,
}

impl<L: LocationGenerator, N: FileNameGenerator> FilePaths<L, N> {
    pub(super) fn new(location_generator: L, file_name_generator: N) -> Self {
        Self {
            location_generator,
            file_name_generator,
        }
    }

    fn next(&self, key: Option<&PartitionKey>) -> String {
        let name = self.file_name_generator.generate_file_name();
        self.location_generator.generate_location(key, &name)
    }
}

/// Appends whole records or batches to a sequence of files with an approximate size target.
pub struct RollingFileAppender<B: FileAppenderBuilder, L, N> {
    builder: B,
    context: AppenderBuilderContext<B::Schema>,
    paths: Arc<FilePaths<L, N>>,
    partition: Option<PartitionKey>,
    target_bytes: usize,
    encryption: Option<AesKeySize>,
    current: Option<B::Appender>,
    files: Vec<DataFileBuilder>,
}

impl<B, L, N> RollingFileAppender<B, L, N>
where
    B: FileAppenderBuilder,
    L: LocationGenerator,
    N: FileNameGenerator,
{
    /// Rolls a physical appender using a fresh path for every file.
    ///
    /// The generators replace the context's output path on the first write to each
    /// file. A supplied encryption key selects the key size. Each file receives
    /// a fresh key and AAD prefix.
    pub fn from_builder(
        builder: B,
        mut context: AppenderBuilderContext<B::Schema>,
        location_generator: L,
        file_name_generator: N,
        target_bytes: usize,
    ) -> Self {
        let encryption = context
            .encryption_key
            .take()
            .map(|key| key.key_size())
            .or_else(|| {
                context
                    .key_metadata
                    .as_ref()
                    .map(|km| km.encryption_key().key_size())
            });
        if encryption.is_some() {
            context.key_metadata = None;
            context.aad_prefix = None;
        }
        Self::new(
            builder,
            context,
            Arc::new(FilePaths::new(location_generator, file_name_generator)),
            None,
            target_bytes,
            encryption,
        )
    }

    pub(super) fn new(
        builder: B,
        context: AppenderBuilderContext<B::Schema>,
        paths: Arc<FilePaths<L, N>>,
        partition: Option<PartitionKey>,
        target_bytes: usize,
        encryption: Option<AesKeySize>,
    ) -> Self {
        Self {
            builder,
            context,
            paths,
            partition,
            target_bytes,
            encryption,
            current: None,
            files: Vec::new(),
        }
    }

    async fn close_current(&mut self) -> Result<()> {
        if let Some(appender) = self.current.take() {
            self.files.push(appender.close().await?);
        }
        Ok(())
    }
}

impl<B, L, N> FileAppender for RollingFileAppender<B, L, N>
where
    B: FileAppenderBuilder,
    B::Schema: Clone,
    B::Data: Sync,
    L: LocationGenerator,
    N: FileNameGenerator,
{
    type Data = B::Data;
    type Output = Vec<DataFileBuilder>;

    async fn write(&mut self, data: &Self::Data) -> Result<()> {
        let appender = match &mut self.current {
            Some(appender) => appender,
            None => {
                let mut context = self.context.clone();
                context.output_path = self.paths.next(self.partition.as_ref());
                if let Some(size) = self.encryption {
                    context.key_metadata = Some(StandardKeyMetadata::generate(size));
                }
                self.current.insert(self.builder.build(context).await?)
            }
        };
        appender.write(data).await?;
        if appender.current_written_size() >= self.target_bytes {
            self.close_current().await?;
        }
        Ok(())
    }

    fn current_row_num(&self) -> usize {
        self.current
            .as_ref()
            .map_or(0, FileAppender::current_row_num)
    }

    fn current_written_size(&self) -> usize {
        self.current
            .as_ref()
            .map_or(0, FileAppender::current_written_size)
    }

    async fn abort(self) -> Result<()> {
        if let Some(appender) = self.current {
            appender.abort().await?;
        }
        Ok(())
    }

    /// Returns file builders in creation order, including the last partial file.
    async fn close(mut self) -> Result<Self::Output> {
        self.close_current().await?;
        Ok(self.files)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::dynamic::BoxFileAppender;
    use crate::formats::test_utils::{CustomAppenderBuilder, CustomRow};
    use crate::io::FileIO;
    use crate::spec::DataFileFormat;
    use crate::writer::file_writer::location_generator::{
        DefaultFileNameGenerator, DefaultLocationGenerator,
    };

    #[tokio::test]
    async fn opens_the_next_file_only_after_reaching_the_target() -> Result<()> {
        let file_io = FileIO::new_with_memory();
        let path = "memory:///data-00000.orc";
        let rolling = RollingFileAppender::from_builder(
            CustomAppenderBuilder,
            AppenderBuilderContext::new(file_io.clone(), "memory:///template"),
            DefaultLocationGenerator::with_data_location("memory://".into()),
            DefaultFileNameGenerator::new("data".into(), None, DataFileFormat::Orc),
            16,
        );
        let mut appender: BoxFileAppender<CustomRow, Vec<DataFileBuilder>> = Box::new(rolling);

        assert_eq!(
            (appender.current_row_num(), appender.current_written_size()),
            (0, 0)
        );
        appender.write(&CustomRow(10)).await?;
        assert_eq!(
            (appender.current_row_num(), appender.current_written_size()),
            (1, 8)
        );
        assert!(!file_io.exists(path).await?);
        appender.write(&CustomRow(20)).await?;
        assert_eq!(
            (appender.current_row_num(), appender.current_written_size()),
            (0, 0)
        );
        assert_eq!(file_io.new_input(path)?.read().await?, "10\n20");
        appender.write(&CustomRow(30)).await?;
        assert_eq!(appender.close().await?.len(), 2);
        assert_eq!(
            file_io
                .new_input("memory:///data-00001.orc")?
                .read()
                .await?,
            "30"
        );
        assert!(!file_io.exists("memory:///template").await?);
        Ok(())
    }
}

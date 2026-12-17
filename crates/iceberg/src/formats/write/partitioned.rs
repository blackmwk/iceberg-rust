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

use super::{FileAppender, validate_partition_tuple};
use crate::spec::{DataFile, PartitionKey};
use crate::writer::{IcebergWriter, IcebergWriterBuilder};
use crate::{Error, ErrorKind, Result};

pub(super) fn builder<B, W, Fut>(
    target_bytes: usize,
    next: impl Fn(Option<&PartitionKey>) -> Result<B> + Send + Sync + 'static,
    build: fn(B, Option<&PartitionKey>) -> Fut,
) -> impl IcebergWriterBuilder<W::Data>
where
    B: 'static,
    W: FileAppender<Output = DataFile> + 'static,
    W::Data: Sync,
    Fut: Future<Output = Result<W>> + Send + 'static,
{
    let next = Arc::new(next);
    AppenderBuilder(move |key: Option<PartitionKey>| {
        let next = next.clone();
        W::rolling(target_bytes, move || {
            let key = key.as_ref();
            let writer = next(key).map(|builder| build(builder, key));
            async move { writer?.await }
        })
    })
}

struct AppenderBuilder<F>(F);

#[async_trait::async_trait]
impl<W, F> IcebergWriterBuilder<W::Data> for AppenderBuilder<F>
where
    F: Fn(Option<PartitionKey>) -> W + Send + Sync + 'static,
    W: FileAppender<Output = Vec<DataFile>> + 'static,
{
    type R = AppenderWriter<W>;

    async fn build(&self, partition_key: Option<PartitionKey>) -> Result<Self::R> {
        // The factory may format the partition path before opening a content writer.
        if let Some(key) = &partition_key {
            validate_partition_tuple(key.spec(), key.data())?;
        }
        Ok(AppenderWriter(Some((self.0)(partition_key))))
    }
}

// IcebergWriter closes through &mut self, while FileAppender consumes the writer.
struct AppenderWriter<W>(Option<W>);

#[async_trait::async_trait]
impl<W> IcebergWriter<W::Data> for AppenderWriter<W>
where W: FileAppender<Output = Vec<DataFile>> + 'static
{
    async fn write(&mut self, input: W::Data) -> Result<()> {
        self.0.as_mut().ok_or_else(closed)?.write(&input).await
    }

    async fn close(&mut self) -> Result<Vec<DataFile>> {
        self.0.take().ok_or_else(closed)?.close().await
    }
}

fn closed() -> Error {
    Error::new(ErrorKind::Unexpected, "Partition writer is closed")
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::formats::test_utils::{CustomEngineSchema, CustomFormatModel, CustomRow};
    use crate::formats::{DataWriteBuilder, FormatModelRegistry};
    use crate::io::FileIO;
    use crate::spec::{DataFileFormat, Literal, PartitionSpec, Schema, Struct};
    use crate::writer::partitioning::PartitioningWriter;
    use crate::writer::partitioning::clustered_writer::ClusteredWriter;
    use crate::writer::partitioning::fanout_writer::FanoutWriter;

    #[rstest]
    #[case::fanout(false)]
    #[case::clustered(true)]
    #[tokio::test]
    async fn identical_partition_values_with_different_specs_use_separate_files(
        #[case] clustered: bool,
    ) -> Result<()> {
        let schema = Arc::new(Schema::builder().build()?);
        let spec = PartitionSpec::builder(schema.clone()).build()?;
        let registry = FormatModelRegistry::new();
        registry.register(CustomFormatModel)?;
        let io = FileIO::new_with_memory();
        let builder = DataWriteBuilder::partitioned(usize::MAX, move |key| {
            let key = key.unwrap();
            let path = format!("memory:///{}.orc", key.spec().spec_id());
            Ok(registry
                .data_write_builder::<CustomRow, CustomEngineSchema>(
                    DataFileFormat::Orc,
                    io.new_output(path)?,
                )?
                .schema(key.schema().clone()))
        });
        let key = |id| {
            PartitionKey::new(
                spec.clone().with_spec_id(id),
                schema.clone(),
                Struct::empty(),
            )
        };
        let mut files = if clustered {
            let mut writer = ClusteredWriter::new(builder);
            writer.write(key(1), CustomRow(10)).await?;
            writer.write(key(2), CustomRow(20)).await?;
            assert!(writer.write(key(1), CustomRow(30)).await.is_err());
            writer.close().await?
        } else {
            let mut writer = FanoutWriter::new(builder);
            writer.write(key(1), CustomRow(10)).await?;
            writer.write(key(2), CustomRow(20)).await?;
            writer.close().await?
        };
        files.sort_by_key(|f| f.partition_spec_id);
        assert_eq!(
            files
                .iter()
                .map(|f| (f.partition_spec_id, f.file_path(), f.record_count()))
                .collect::<Vec<_>>(),
            vec![(1, "memory:///1.orc", 1), (2, "memory:///2.orc", 1)]
        );
        Ok(())
    }

    #[tokio::test]
    async fn invalid_partition_fails_before_path_generation() -> Result<()> {
        let schema = Arc::new(Schema::builder().build()?);
        let spec = PartitionSpec::builder(schema.clone()).build()?;
        let key = PartitionKey::new(spec, schema, Struct::from_iter([Some(Literal::int(1))]));
        let builder = DataWriteBuilder::<CustomRow, CustomEngineSchema>::partitioned(1, |_| {
            panic!("invalid partition reached the file factory")
        });
        let mut writer = FanoutWriter::new(builder);
        let err = writer.write(key, CustomRow(1)).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DataInvalid);
        assert!(writer.close().await?.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn factory_errors_propagate_on_write_and_close_consumes_the_appender() -> Result<()> {
        let builder = DataWriteBuilder::<CustomRow, CustomEngineSchema>::partitioned(1, |key| {
            assert!(key.is_none());
            Err(Error::new(ErrorKind::DataInvalid, "invalid output path"))
        });
        let mut writer = builder.build(None).await?;
        assert_eq!(
            writer.write(CustomRow(1)).await.unwrap_err().kind(),
            ErrorKind::DataInvalid
        );
        assert!(writer.close().await?.is_empty());
        assert!(writer.close().await.is_err());
        assert!(writer.write(CustomRow(2)).await.is_err());
        Ok(())
    }
}

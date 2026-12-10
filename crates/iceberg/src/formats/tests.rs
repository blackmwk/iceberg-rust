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

use futures::TryStreamExt;

use super::*;
use crate::io::{FileIO, OutputFile};
use crate::spec::{DataContentType, DataFileFormat, PartitionSpec, Schema, Struct};

#[derive(Clone, Debug, PartialEq, Eq)]
struct CustomRow(i64);

#[derive(Debug)]
struct CustomEngineSchema;

#[derive(Debug)]
struct CustomFormatModel;

struct CustomReadBuilder;

impl FormatReadBuilder for CustomReadBuilder {
    type Data = CustomRow;
    type Schema = CustomEngineSchema;
    type Reader = futures::stream::Iter<std::vec::IntoIter<crate::Result<CustomRow>>>;

    async fn build(
        &self,
        context: ReaderBuilderContext<Self::Schema>,
    ) -> crate::Result<Self::Reader> {
        let bytes = context.input_file().read().await?;
        let text = std::str::from_utf8(&bytes).unwrap();
        let rows: Vec<_> = text
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| Ok(CustomRow(l.parse::<i64>().unwrap())))
            .collect();
        Ok(futures::stream::iter(rows))
    }
}

struct CustomWriteBuilder;

struct CustomAppender {
    output_file: OutputFile,
    rows: Vec<i64>,
}

impl FileAppender for CustomAppender {
    type Data = CustomRow;

    async fn write(&mut self, data: &CustomRow) -> crate::Result<()> {
        self.rows.push(data.0);
        Ok(())
    }

    fn current_row_num(&self) -> usize {
        self.rows.len()
    }

    fn current_written_size(&self) -> usize {
        self.rows.len() * 8
    }

    async fn close(self) -> crate::Result<crate::spec::DataFileBuilder> {
        let payload = self
            .rows
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        let len = payload.len() as u64;
        let location = self.output_file.location().to_string();
        self.output_file.write(payload.into()).await?;
        let mut b = crate::spec::DataFileBuilder::default();
        b.content(DataContentType::Data)
            .file_path(location)
            .file_format(DataFileFormat::Orc)
            .partition(Struct::empty())
            .record_count(self.rows.len() as u64)
            .file_size_in_bytes(len);
        Ok(b)
    }
}

impl FormatWriteBuilder for CustomWriteBuilder {
    type Data = CustomRow;
    type Schema = CustomEngineSchema;
    type Writer = CustomAppender;

    async fn build(
        &self,
        context: WriterBuilderContext<Self::Schema>,
    ) -> crate::Result<Self::Writer> {
        Ok(CustomAppender {
            output_file: context.into_output_file(),
            rows: Vec::new(),
        })
    }
}

impl FormatModel for CustomFormatModel {
    type Data = CustomRow;
    type Schema = CustomEngineSchema;
    type ReaderBuilder = CustomReadBuilder;
    type WriterBuilder = CustomWriteBuilder;

    fn format(&self) -> DataFileFormat {
        DataFileFormat::Orc
    }

    fn read_builder(&self) -> Self::ReaderBuilder {
        CustomReadBuilder
    }
    fn write_builder(&self) -> Self::WriterBuilder {
        CustomWriteBuilder
    }
}

#[tokio::test]
async fn registry_registers_custom_non_arrow_model_and_isolates_instances() {
    let isolated = FormatModelRegistry::new();
    assert!(
        isolated
            .model::<CustomRow, CustomEngineSchema>(DataFileFormat::Orc)
            .is_err()
    );

    isolated.register(Arc::new(CustomFormatModel)).unwrap();
    assert_eq!(
        isolated
            .model::<(), CustomEngineSchema>(DataFileFormat::Orc)
            .unwrap_err()
            .kind(),
        crate::ErrorKind::FeatureUnsupported,
    );
    assert_eq!(
        isolated
            .model::<CustomRow, ()>(DataFileFormat::Orc)
            .unwrap_err()
            .kind(),
        crate::ErrorKind::DataInvalid,
    );
    assert!(
        FormatModelRegistry::default_registry()
            .model::<CustomRow, CustomEngineSchema>(DataFileFormat::Orc)
            .is_err()
    );

    let file_io = FileIO::new_with_memory();
    let path = "memory:///custom/data.orc";
    let schema = Arc::new(Schema::builder().build().unwrap());
    let spec = PartitionSpec::builder(schema.clone())
        .with_spec_id(3)
        .build()
        .unwrap();
    let mut writer = isolated
        .data_write_builder::<CustomRow, CustomEngineSchema>(
            DataFileFormat::Orc,
            file_io.new_output(path).unwrap(),
        )
        .unwrap()
        .schema(schema.clone())
        .spec(spec)
        .engine_schema(CustomEngineSchema)
        .build()
        .await
        .unwrap();
    writer.write(&CustomRow(10)).await.unwrap();
    writer.write(&CustomRow(25)).await.unwrap();
    let df = writer.close().await.unwrap();
    assert_eq!(df.file_format(), DataFileFormat::Orc);
    assert_eq!(df.record_count(), 2);
    assert_eq!(df.partition_spec_id, 3);

    let rows: Vec<CustomRow> = isolated
        .read_builder::<CustomRow, CustomEngineSchema>(
            DataFileFormat::Orc,
            file_io.new_input(path).unwrap(),
        )
        .unwrap()
        .project(schema)
        .engine_projection(CustomEngineSchema)
        .build()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(rows, vec![CustomRow(10), CustomRow(25)]);
}

#[tokio::test]
async fn typed_and_shared_builders_open_independent_files() -> crate::Result<()> {
    let io = FileIO::new_with_memory();
    let model = CustomFormatModel;
    let reader = model.read_builder();
    let writer = model.write_builder();
    let registry = FormatModelRegistry::new();
    registry.register(Arc::new(model))?;
    let shared = registry.model::<CustomRow, CustomEngineSchema>(DataFileFormat::Orc)?;
    let shared_reader: Arc<
        dyn dynamic::DynFormatReadBuilder<Data = CustomRow, Schema = CustomEngineSchema>,
    > = shared.read_builder();
    let shared_writer: Arc<
        dyn dynamic::DynFormatWriteBuilder<Data = CustomRow, Schema = CustomEngineSchema>,
    > = shared.write_builder();

    for id in [10, 25] {
        let path = format!("memory:///typed-{id}");
        let context = WriterBuilderContext::builder()
            .with_output_file(io.new_output(&path)?)
            .with_engine_schema(CustomEngineSchema)
            .build();
        assert_eq!(
            (context.content(), context.overwrite()),
            (DataContentType::Data, false)
        );
        let mut appender: CustomAppender = writer.build(context).await?;
        appender.write(&CustomRow(id)).await?;
        appender.close().await?;
        let stream = shared_reader
            .build(ReaderBuilderContext::new(io.new_input(&path)?))
            .await?;
        assert_eq!(stream.try_collect::<Vec<_>>().await?, [CustomRow(id)]);

        let path = format!("memory:///shared-{id}");
        let mut appender = shared_writer
            .build(WriterBuilderContext::new(io.new_output(&path)?))
            .await?;
        appender.write(&CustomRow(id)).await?;
        appender.close().await?;
        let context = ReaderBuilderContext::builder()
            .with_input_file(io.new_input(&path)?)
            .with_engine_projection(CustomEngineSchema)
            .with_batch_size(1)
            .build();
        assert_eq!(
            (context.batch_size(), context.case_sensitive()),
            (Some(1), true)
        );
        let stream: <CustomReadBuilder as FormatReadBuilder>::Reader =
            reader.build(context).await?;
        assert_eq!(stream.try_collect::<Vec<_>>().await?, [CustomRow(id)]);
    }
    Ok(())
}

#[test]
fn output_file_requires_a_key_for_an_aad_prefix() -> crate::Result<()> {
    let io = FileIO::new_with_memory();
    let context = WriterBuilderContext::<()>::builder()
        .with_output_file(io.new_output("memory:///encrypted.orc")?)
        .with_aad_prefix(b"prefix".as_slice())
        .build();
    let err = context.into_output_file_with_key_metadata().unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::DataInvalid);
    Ok(())
}

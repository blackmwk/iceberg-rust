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

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef as ArrowSchemaRef;
use futures::TryStreamExt;

use super::*;
use crate::encryption::{SecureKey, StandardKeyMetadata};
use crate::io::{FileIO, InputFile, OutputFile};
use crate::spec::{
    DataContentType, DataFileFormat, Literal, NameMapping, PartitionSpec, Schema, SchemaRef, Struct,
};

#[derive(Clone, Debug, PartialEq, Eq)]
struct CustomRow(i64);

#[derive(Clone, Debug)]
struct CustomEngineSchema;

#[derive(Debug)]
struct CustomFormatModel;

struct CustomReadBuilder {
    input_file: InputFile,
}

#[async_trait::async_trait]
impl FormatReadBuilder for CustomReadBuilder {
    type Data = CustomRow;
    type Schema = CustomEngineSchema;

    fn split(&mut self, _start: u64, _length: u64) {}
    fn project(&mut self, _schema: SchemaRef) {}
    fn engine_projection(&mut self, _schema: CustomEngineSchema) {}
    fn id_to_constant(&mut self, _constants: HashMap<i32, Literal>) {}
    fn name_mapping(&mut self, _name_mapping: Arc<NameMapping>) {}
    fn key_metadata(&mut self, _key_metadata: Vec<u8>) {}

    async fn build(self: Box<Self>) -> crate::Result<BoxBatchStream<CustomRow>> {
        let bytes = self.input_file.read().await?;
        let text = std::str::from_utf8(&bytes).unwrap();
        let rows: Vec<crate::Result<CustomRow>> = text
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| Ok(CustomRow(l.parse::<i64>().unwrap())))
            .collect();
        Ok(Box::pin(futures::stream::iter(rows)))
    }
}

struct CustomWriteBuilder {
    output_file: OutputFile,
}

struct CustomAppender {
    output_file: OutputFile,
    rows: Vec<i64>,
}

#[async_trait::async_trait]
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

    async fn close(self: Box<Self>) -> crate::Result<crate::spec::DataFileBuilder> {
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

#[async_trait::async_trait]
impl FormatWriteBuilder for CustomWriteBuilder {
    type Data = CustomRow;
    type Schema = CustomEngineSchema;

    fn schema(&mut self, _schema: SchemaRef) {}
    fn engine_schema(&mut self, _schema: CustomEngineSchema) {}
    fn content(&mut self, _content: DataContentType) {}
    fn overwrite(&mut self) {}
    fn key_metadata(&mut self, _key_metadata: StandardKeyMetadata) {}
    fn file_encryption_key(&mut self, _encryption_key: SecureKey) {}
    fn aad_prefix(&mut self, _aad_prefix: Box<[u8]>) {}

    async fn build(self: Box<Self>) -> crate::Result<Box<dyn FileAppender<Data = CustomRow>>> {
        Ok(Box::new(CustomAppender {
            output_file: self.output_file,
            rows: Vec::new(),
        }))
    }
}

impl FormatModel for CustomFormatModel {
    type Data = CustomRow;
    type Schema = CustomEngineSchema;

    fn format(&self) -> DataFileFormat {
        DataFileFormat::Orc
    }

    fn read_builder(&self, input_file: InputFile) -> ReadBuilder<CustomRow, CustomEngineSchema> {
        ReadBuilder::new(Box::new(CustomReadBuilder { input_file }))
    }

    fn write_builder(
        &self,
        output_file: OutputFile,
    ) -> ModelWriteBuilder<CustomRow, CustomEngineSchema> {
        ModelWriteBuilder::new(Box::new(CustomWriteBuilder { output_file }))
    }
}

#[tokio::test]
async fn registry_registers_custom_non_arrow_model_and_isolates_instances() {
    let isolated = FormatModelRegistry::new();
    assert!(
        isolated
            .model::<RecordBatch, ArrowSchemaRef>(DataFileFormat::Parquet)
            .is_err()
    );

    isolated.register(Arc::new(CustomFormatModel)).unwrap();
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

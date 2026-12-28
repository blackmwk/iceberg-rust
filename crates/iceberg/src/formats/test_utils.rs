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

use std::pin::Pin;
use std::task::{Context, Poll};

use futures::Stream;

use super::{
    AppenderBuilderContext, FileAppender, FileAppenderBuilder, FileReader, FileReaderBuilder,
    FormatModel, ReaderBuilderContext,
};
use crate::io::OutputFile;
use crate::spec::{DataContentType, DataFileBuilder, DataFileFormat, Struct};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CustomRow(pub(super) i64);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CustomEngineSchema;

#[derive(Debug)]
pub(super) struct CustomFormatModel;

pub(super) struct CustomReader {
    schema: CustomEngineSchema,
    rows: std::vec::IntoIter<CustomRow>,
}

impl Stream for CustomReader {
    type Item = crate::Result<CustomRow>;

    fn poll_next(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Poll::Ready(self.rows.next().map(Ok))
    }
}

impl FileReader for CustomReader {
    type Data = CustomRow;
    type Schema = CustomEngineSchema;

    fn schema(&self) -> &Self::Schema {
        &self.schema
    }
}

pub(super) struct CustomReaderBuilder;

impl FileReaderBuilder for CustomReaderBuilder {
    type Data = CustomRow;
    type Schema = CustomEngineSchema;
    type Reader = CustomReader;

    async fn build(
        &self,
        context: ReaderBuilderContext<Self::Schema>,
    ) -> crate::Result<Self::Reader> {
        let bytes = context.input_file.read().await?;
        let text = std::str::from_utf8(&bytes).unwrap();
        let rows: Vec<_> = text
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| CustomRow(l.parse::<i64>().unwrap()))
            .collect();
        Ok(CustomReader {
            schema: context.engine_projection.unwrap_or(CustomEngineSchema),
            rows: rows.into_iter(),
        })
    }
}

pub(super) struct CustomAppenderBuilder;

pub(super) struct CustomAppender {
    output_file: OutputFile,
    rows: Vec<i64>,
}

impl FileAppender for CustomAppender {
    type Data = CustomRow;
    type Output = DataFileBuilder;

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

    async fn abort(self) -> crate::Result<()> {
        Ok(())
    }

    async fn close(self) -> crate::Result<DataFileBuilder> {
        let payload = self
            .rows
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        let len = payload.len() as u64;
        let location = self.output_file.location().to_string();
        self.output_file.write(payload.into()).await?;
        let mut b = DataFileBuilder::default();
        b.content(DataContentType::Data)
            .file_path(location)
            .file_format(DataFileFormat::Orc)
            .partition(Struct::empty())
            .record_count(self.rows.len() as u64)
            .file_size_in_bytes(len);
        Ok(b)
    }
}

impl FileAppenderBuilder for CustomAppenderBuilder {
    type Data = CustomRow;
    type Schema = CustomEngineSchema;
    type Appender = CustomAppender;

    async fn build(
        &self,
        context: AppenderBuilderContext<Self::Schema>,
    ) -> crate::Result<Self::Appender> {
        Ok(CustomAppender {
            output_file: context.file_io.new_output(context.output_path)?,
            rows: Vec::new(),
        })
    }
}

impl FormatModel for CustomFormatModel {
    type Data = CustomRow;
    type Schema = CustomEngineSchema;
    type ReaderBuilder = CustomReaderBuilder;
    type AppenderBuilder = CustomAppenderBuilder;

    fn format(&self) -> DataFileFormat {
        DataFileFormat::Orc
    }

    fn reader_builder(&self) -> Self::ReaderBuilder {
        CustomReaderBuilder
    }
    fn appender_builder(&self) -> Self::AppenderBuilder {
        CustomAppenderBuilder
    }
}

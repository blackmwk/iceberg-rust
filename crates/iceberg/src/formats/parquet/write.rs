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
use parquet::file::metadata::KeyValue;

use crate::arrow::{coerce_batch_to_arrow_schema, schema_to_arrow_schema};
use crate::formats::{
    AppenderBuilderContext, FileAppender, FileAppenderBuilder, ensure_output_writable,
    resolve_encryption_key_metadata,
};
use crate::spec::{DataContentType, DataFileBuilder, SchemaRef, TableProperties};
use crate::writer::CurrentFileStatus;
use crate::writer::base_writer::position_delete_writer::{
    position_delete_schema, validate_position_delete_batch,
};
use crate::writer::file_writer::{FileWriter, ParquetWriter, ParquetWriterBuilder};
use crate::{Error, ErrorKind, Result};

/// Opens single-file Parquet writers for Arrow record batches.
pub struct ParquetAppenderBuilder;

const DELETE_PROPERTY_OVERRIDES: &[(&str, &str)] = &[
    (
        "write.delete.parquet.compression-codec",
        "write.parquet.compression-codec",
    ),
    (
        "write.delete.parquet.compression-level",
        "write.parquet.compression-level",
    ),
    (
        "write.delete.parquet.row-group-size-bytes",
        "write.parquet.row-group-size-bytes",
    ),
    (
        "write.delete.parquet.page-size-bytes",
        "write.parquet.page-size-bytes",
    ),
    (
        "write.delete.parquet.page-row-limit",
        "write.parquet.page-row-limit",
    ),
    (
        "write.delete.parquet.dict-size-bytes",
        "write.parquet.dict-size-bytes",
    ),
];

fn parquet_writer_builder(
    mut properties: HashMap<String, String>,
    metadata: HashMap<String, String>,
    content: DataContentType,
    schema: SchemaRef,
) -> Result<ParquetWriterBuilder> {
    if content != DataContentType::Data {
        for &(delete_key, data_key) in DELETE_PROPERTY_OVERRIDES {
            if let Some(val) = properties.remove(delete_key) {
                properties.insert(data_key.to_string(), val);
            }
        }
    }

    let mut builder =
        ParquetWriterBuilder::from_table_properties(&TableProperties::new(&properties), schema)?;
    if !metadata.is_empty() {
        let mut kv: Vec<KeyValue> = metadata
            .into_iter()
            .map(|(k, v)| KeyValue::new(k, Some(v)))
            .collect();
        kv.sort_by(|a, b| a.key.cmp(&b.key));
        builder = builder.with_key_value_metadata(kv);
    }

    Ok(builder)
}

impl FileAppenderBuilder for ParquetAppenderBuilder {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;
    type Appender = ParquetFileAppender;

    async fn build(&self, context: AppenderBuilderContext<Self::Schema>) -> Result<Self::Appender> {
        ParquetFileAppender::new(context).await
    }
}

/// Appends Arrow record batches to one Parquet file.
pub struct ParquetFileAppender {
    writer: ParquetWriter,
    target_arrow_schema: ArrowSchemaRef,
    engine_schema: Option<ArrowSchemaRef>,
    content: DataContentType,
}

impl ParquetFileAppender {
    async fn new(context: AppenderBuilderContext<ArrowSchemaRef>) -> Result<Self> {
        let AppenderBuilderContext {
            file_io,
            output_path,
            schema,
            engine_schema,
            content,
            properties,
            metadata,
            creation_mode,
            key_metadata,
            encryption_key,
            aad_prefix,
            ..
        } = context;
        let schema = match (content, schema) {
            (DataContentType::PositionDeletes, None) => position_delete_schema(),
            (DataContentType::PositionDeletes, Some(s)) => {
                if s.as_struct() != position_delete_schema().as_struct() {
                    return Err(Error::new(
                        ErrorKind::DataInvalid,
                        "Position deletes require the canonical (file_path, pos) schema",
                    ));
                }
                s
            }
            (_, Some(s)) => s,
            (_, None) => {
                return Err(Error::new(
                    ErrorKind::DataInvalid,
                    "Schema must be set before building Parquet writer",
                ));
            }
        };

        let output_file = file_io.new_output(output_path)?;
        ensure_output_writable(&output_file, creation_mode).await?;
        let target_arrow_schema = Arc::new(schema_to_arrow_schema(&schema)?);
        let builder = parquet_writer_builder(properties, metadata, content, schema)?;
        let key_metadata =
            resolve_encryption_key_metadata(key_metadata, encryption_key, aad_prefix)?;
        let writer = builder.build_with_key_metadata(output_file, key_metadata)?;
        Ok(Self {
            writer,
            target_arrow_schema,
            engine_schema,
            content,
        })
    }
}

impl FileAppender for ParquetFileAppender {
    type Data = RecordBatch;
    type Output = DataFileBuilder;

    async fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        if self.content == DataContentType::PositionDeletes {
            validate_position_delete_batch(batch)?;
        }
        let coerced = coerce_batch_to_arrow_schema(
            batch,
            &self.target_arrow_schema,
            self.engine_schema.as_ref(),
        )?;
        self.writer.write(coerced.as_ref()).await
    }

    fn current_row_num(&self) -> usize {
        self.writer.current_row_num()
    }

    fn current_written_size(&self) -> usize {
        self.writer.current_written_size()
    }

    async fn abort(self) -> Result<()> {
        self.writer.abort().await
    }

    async fn close(self) -> Result<DataFileBuilder> {
        let mut builder = self.writer.close_file().await?;
        builder.content(self.content);
        Ok(builder)
    }
}

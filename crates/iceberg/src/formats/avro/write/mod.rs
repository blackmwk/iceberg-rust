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

mod convert;

use std::collections::HashMap;
use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_avro::compression::CompressionCodec as AvroCompressionCodec;
use arrow_avro::schema::SCHEMA_METADATA_KEY;
use arrow_avro::writer::{Writer as ArrowAvroWriter, WriterBuilder as AvroWriterBuilder};
use arrow_schema::{FieldRef, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef};
use bytes::Bytes;

use self::convert::{
    annotate_avro_timestamps, rewrite_array_for_avro_writer, rewrite_field_for_avro_writer,
};
use super::ocf::{IcebergAvroOcfFormat, OCF_META_PREFIX};
use crate::arrow::{coerce_batch_to_arrow_schema, schema_to_arrow_schema};
use crate::avro::schema_to_avro_schema;
use crate::encryption::{EncryptedOutputFile, StandardKeyMetadata};
use crate::formats::{
    AppenderBuilderContext, FileAppender, FileAppenderBuilder, ensure_output_writable,
    resolve_encryption_key_metadata,
};
use crate::io::OutputFile;
use crate::metadata_columns::RESERVED_FIELD_ID_DELETE_FILE_PATH;
use crate::spec::{DataContentType, DataFileBuilder, DataFileFormat, Datum, Struct, Type};
use crate::writer::base_writer::position_delete_writer::{
    position_delete_schema, validate_position_delete_batch,
};
use crate::{Error, ErrorKind, Result};

const PROPERTY_AVRO_COMPRESSION: &str = "write.avro.compression-codec";
const PROPERTY_DELETE_AVRO_COMPRESSION: &str = "write.delete.avro.compression-codec";

/// Opens single-file Avro writers for Arrow record batches.
pub struct AvroAppenderBuilder;

fn parse_avro_compression(
    properties: &HashMap<String, String>,
    content: DataContentType,
) -> Result<Option<AvroCompressionCodec>> {
    let raw = if content != DataContentType::Data
        && let Some(del_codec) = properties.get(PROPERTY_DELETE_AVRO_COMPRESSION)
    {
        del_codec.as_str()
    } else {
        properties
            .get(PROPERTY_AVRO_COMPRESSION)
            .map_or("gzip", String::as_str)
    };

    match raw.to_ascii_lowercase().as_str() {
        "gzip" | "deflate" => Ok(Some(AvroCompressionCodec::Deflate)),
        "snappy" => Ok(Some(AvroCompressionCodec::Snappy)),
        "zstd" | "zstandard" => Ok(Some(AvroCompressionCodec::ZStandard)),
        "uncompressed" | "none" | "null" => Ok(None),
        other => Err(Error::new(
            ErrorKind::DataInvalid,
            format!(
                "Invalid Avro compression codec: {other}. Supported codecs: gzip, deflate, snappy, zstd, uncompressed"
            ),
        )),
    }
}

impl FileAppenderBuilder for AvroAppenderBuilder {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;
    type Appender = AvroFileAppender;

    async fn build(&self, context: AppenderBuilderContext<Self::Schema>) -> Result<Self::Appender> {
        AvroFileAppender::new(context).await
    }
}

// arrow-avro exposes its sink only when the writer is consumed.
#[derive(Default)]
struct OcfBuffer {
    bytes: Vec<u8>,
    len: Arc<AtomicUsize>,
}

impl Write for OcfBuffer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.bytes.extend_from_slice(buf);
        self.len.store(self.bytes.len(), Ordering::Relaxed);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Appends Arrow record batches to one Avro file.
pub struct AvroFileAppender {
    output_file: OutputFile,
    target_arrow_schema: ArrowSchemaRef,
    writer_arrow_schema: ArrowSchemaRef,
    engine_schema: Option<ArrowSchemaRef>,
    content: DataContentType,
    writer: ArrowAvroWriter<OcfBuffer, IcebergAvroOcfFormat>,
    current_row_num: usize,
    encoded_bytes: Arc<AtomicUsize>,
    key_metadata: Option<StandardKeyMetadata>,
    min_delete_path: Option<String>,
    max_delete_path: Option<String>,
}

impl AvroFileAppender {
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
                    "Schema must be set before building Avro writer",
                ));
            }
        };

        let output_file = file_io.new_output(output_path)?;
        ensure_output_writable(&output_file, creation_mode).await?;
        let codec = parse_avro_compression(&properties, content)?;

        let avro_schema = schema_to_avro_schema("table", &schema)?;
        let mut avro_schema_val = serde_json::to_value(&avro_schema)?;
        annotate_avro_timestamps(
            &mut avro_schema_val,
            &Type::Struct(schema.as_struct().clone()),
        );
        let avro_schema_json = serde_json::to_string(&avro_schema_val)?;

        let target_arrow_schema = Arc::new(schema_to_arrow_schema(&schema)?);
        let writer_fields: Vec<FieldRef> = target_arrow_schema
            .fields()
            .iter()
            .map(|f| Arc::new(rewrite_field_for_avro_writer(f)))
            .collect();
        let mut schema_meta = HashMap::with_capacity(2 + metadata.len());
        schema_meta.insert(SCHEMA_METADATA_KEY.to_string(), avro_schema_json);
        for (k, v) in metadata {
            schema_meta.insert(format!("{OCF_META_PREFIX}{k}"), v);
        }
        schema_meta
            .entry(format!("{OCF_META_PREFIX}iceberg.schema"))
            .or_insert(serde_json::to_string(schema.as_ref())?);
        let writer_arrow_schema =
            Arc::new(ArrowSchema::new_with_metadata(writer_fields, schema_meta));

        let key_metadata =
            resolve_encryption_key_metadata(key_metadata, encryption_key, aad_prefix)?;
        let buffer = OcfBuffer::default();
        let encoded_bytes = Arc::clone(&buffer.len);
        let writer = AvroWriterBuilder::new(writer_arrow_schema.as_ref().clone())
            .with_compression(codec)
            .build::<_, IcebergAvroOcfFormat>(buffer)
            .map_err(|e| {
                Error::new(
                    ErrorKind::Unexpected,
                    "Failed to initialize Avro OCF writer",
                )
                .with_source(e)
            })?;

        Ok(Self {
            output_file,
            target_arrow_schema,
            writer_arrow_schema,
            engine_schema,
            content,
            writer,
            current_row_num: 0,
            encoded_bytes,
            key_metadata,
            min_delete_path: None,
            max_delete_path: None,
        })
    }

    fn update_position_delete_bounds(&mut self, batch: &RecordBatch) {
        if let Some(paths) = batch.column(0).as_string_opt::<i32>() {
            for val in paths.iter().flatten() {
                if self.min_delete_path.as_deref().is_none_or(|min| val < min) {
                    self.min_delete_path = Some(val.to_string());
                }
                if self.max_delete_path.as_deref().is_none_or(|max| val > max) {
                    self.max_delete_path = Some(val.to_string());
                }
            }
        }
    }
}

impl FileAppender for AvroFileAppender {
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
        if coerced.num_rows() == 0 {
            return Ok(());
        }

        if self.content == DataContentType::PositionDeletes {
            self.update_position_delete_bounds(coerced.as_ref());
        }

        let avro_batch = if self.target_arrow_schema.fields() == self.writer_arrow_schema.fields() {
            let options = RecordBatchOptions::new().with_row_count(Some(coerced.num_rows()));
            RecordBatch::try_new_with_options(
                self.writer_arrow_schema.clone(),
                coerced.columns().to_vec(),
                &options,
            )
            .map_err(|e| {
                Error::new(
                    ErrorKind::DataInvalid,
                    format!("Failed to rebind batch schema for Avro writer: {e}"),
                )
            })?
        } else {
            let cols = coerced
                .columns()
                .iter()
                .zip(self.writer_arrow_schema.fields())
                .map(|(col, f)| rewrite_array_for_avro_writer(col, f))
                .collect::<Result<Vec<_>>>()?;
            let options = RecordBatchOptions::new().with_row_count(Some(coerced.num_rows()));
            RecordBatch::try_new_with_options(self.writer_arrow_schema.clone(), cols, &options)
                .map_err(|e| {
                    Error::new(
                        ErrorKind::DataInvalid,
                        format!("Failed to convert batch for Avro writer: {e}"),
                    )
                })?
        };

        self.writer.write(&avro_batch).map_err(|e| {
            Error::new(ErrorKind::Unexpected, "Failed to write Avro batch").with_source(e)
        })?;
        self.current_row_num += avro_batch.num_rows();
        Ok(())
    }

    fn current_row_num(&self) -> usize {
        self.current_row_num
    }

    fn current_written_size(&self) -> usize {
        self.encoded_bytes.load(Ordering::Relaxed)
    }

    async fn abort(self) -> Result<()> {
        // The OCF is buffered until close. No storage writer has been opened.
        Ok(())
    }

    async fn close(mut self) -> Result<DataFileBuilder> {
        self.writer.finish().map_err(|e| {
            Error::new(ErrorKind::Unexpected, "Failed to finish Avro OCF writer").with_source(e)
        })?;
        let plaintext = Bytes::from(self.writer.into_inner().bytes);
        let location = self.output_file.location().to_string();

        let (stored_size, encoded_key_metadata) = match self.key_metadata {
            Some(km) => {
                let encrypted_out = EncryptedOutputFile::new(self.output_file, km);
                let file_meta = encrypted_out.write(plaintext).await?;
                let updated_km = encrypted_out.key_metadata_with_saved_file_metadata(&file_meta);
                (file_meta.size, Some(updated_km.encode()?.into_vec()))
            }
            None => {
                let file_meta =
                    crate::io::write_and_close(self.output_file.writer().await?, plaintext).await?;
                (file_meta.size, None)
            }
        };

        let mut lower_bounds = HashMap::new();
        let mut upper_bounds = HashMap::new();
        if let (Some(min_path), Some(max_path)) = (self.min_delete_path, self.max_delete_path) {
            lower_bounds.insert(RESERVED_FIELD_ID_DELETE_FILE_PATH, Datum::string(min_path));
            upper_bounds.insert(RESERVED_FIELD_ID_DELETE_FILE_PATH, Datum::string(max_path));
        }

        let mut builder = DataFileBuilder::default();
        builder
            .content(self.content)
            .file_path(location)
            .file_format(DataFileFormat::Avro)
            .partition(Struct::empty())
            .record_count(self.current_row_num as u64)
            .file_size_in_bytes(stored_size)
            .lower_bounds(lower_bounds)
            .upper_bounds(upper_bounds)
            .key_metadata(encoded_key_metadata);
        Ok(builder)
    }
}

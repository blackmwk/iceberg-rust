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

//! Parquet file format model for Apache Iceberg.
//!
//! Register [`ParquetFormatModel`] with a table's format registry.
//!
//! ```
//! use iceberg::formats::FormatModelRegistry;
//! use iceberg::table::Table;
//! use iceberg_format_parquet::ParquetFormatModel;
//!
//! let registry = FormatModelRegistry::new();
//! registry.register(ParquetFormatModel)?;
//! let table_builder = Table::builder().format_model_registry(registry);
//! # Ok::<(), iceberg::Error>(())
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{Schema as ArrowSchema, SchemaRef as ArrowSchemaRef};
use futures::StreamExt;
use iceberg::arrow::{
    ArrowBatchReader, ArrowReader, ArrowReaderOptions, ParquetReadOptions, RecordBatchTransformer,
    coerce_batch_to_arrow_schema, schema_to_arrow_schema,
};
use iceberg::formats::{
    FileAppender, FileReaderBuilder, FormatModel, FormatWriteBuilder, ReaderBuilderContext,
    WriterBuilderContext, ensure_output_writable,
};
use iceberg::metadata_columns::{
    RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER, RESERVED_FIELD_ID_POS,
    RESERVED_FIELD_ID_ROW_ID, is_metadata_field,
};
use iceberg::spec::{DataContentType, DataFileBuilder, DataFileFormat, SchemaRef, TableProperties};
use iceberg::writer::CurrentFileStatus;
use iceberg::writer::base_writer::position_delete_writer::{
    position_delete_schema, validate_position_delete_batch,
};
use iceberg::writer::file_writer::{FileWriter, ParquetWriter, ParquetWriterBuilder};
use iceberg::{Error, ErrorKind, Result};
use parquet::arrow::{ParquetRecordBatchStreamBuilder, ProjectionMask};
use parquet::file::metadata::KeyValue;

/// [`FormatModel`] for reading and writing Parquet files as Arrow [`RecordBatch`]es.
#[derive(Clone, Debug, Default)]
pub struct ParquetFormatModel;

impl ParquetFormatModel {
    /// Creates a new [`ParquetFormatModel`].
    pub fn new() -> Self {
        Self
    }
}

impl FormatModel for ParquetFormatModel {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;
    type ReaderBuilder = ParquetReadBuilder;
    type WriterBuilder = ParquetWriteBuilder;

    fn format(&self) -> DataFileFormat {
        DataFileFormat::Parquet
    }

    fn read_builder(&self) -> Self::ReaderBuilder {
        ParquetReadBuilder
    }

    fn write_builder(&self) -> Self::WriterBuilder {
        ParquetWriteBuilder
    }
}

/// Opens Parquet files as Arrow record batch streams.
pub struct ParquetReadBuilder;

impl FileReaderBuilder for ParquetReadBuilder {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;
    type Reader = ArrowBatchReader;

    async fn build(&self, context: ReaderBuilderContext<Self::Schema>) -> Result<Self::Reader> {
        let ReaderBuilderContext {
            input_file,
            projected_schema,
            properties,
            id_to_constant,
            filter,
            key_metadata,
            batch_size,
            split,
            name_mapping,
            engine_projection,
            ..
        } = context;
        let file_meta = input_file.metadata().await?;
        let file_read = input_file.reader().await?;

        let row_group_filtering_enabled = properties
            .get("iceberg.parquet.row-group-filtering-enabled")
            .and_then(|v| v.parse::<bool>().ok())
            .unwrap_or(true);
        let row_selection_enabled = properties
            .get("iceberg.parquet.row-selection-enabled")
            .and_then(|v| v.parse::<bool>().ok())
            .unwrap_or(false);
        let batch_size = batch_size.or_else(|| {
            properties
                .get("read.parquet.vectorization.batch-size")
                .and_then(|v| v.parse::<usize>().ok())
        });

        let parquet_read_options = ParquetReadOptions::builder()
            .with_preload_page_index(row_selection_enabled && filter.is_some())
            .build();
        let (file_reader, metadata) = ArrowReader::build_parquet_reader(
            file_read,
            file_meta.size,
            parquet_read_options,
            key_metadata.as_ref().map(|metadata| metadata.as_bytes()),
        )
        .await?;

        let data_field_ids: Vec<_> = projected_schema
            .iter()
            .flat_map(|schema| schema.as_struct().fields())
            .map(|field| field.id)
            .filter(|id| !is_metadata_field(*id))
            .collect();
        let install_row_number = projected_schema.as_ref().is_some_and(|schema| {
            schema.field_by_id(RESERVED_FIELD_ID_POS).is_some() || data_field_ids.is_empty()
        });
        let (metadata, positional) = ArrowReader::prepare_parquet_metadata(
            metadata,
            projected_schema.as_deref(),
            name_mapping.as_deref(),
            install_row_number,
        )?;
        let mut builder = ParquetRecordBatchStreamBuilder::new_with_metadata(file_reader, metadata);

        if let Some(schema) = &projected_schema {
            let mut mask = if data_field_ids.is_empty() {
                ProjectionMask::none(builder.parquet_schema().num_columns())
            } else {
                ArrowReader::get_arrow_projection_mask(
                    &data_field_ids,
                    schema,
                    builder.parquet_schema(),
                    builder.schema(),
                    positional,
                )?
            };
            for id in [
                RESERVED_FIELD_ID_ROW_ID,
                RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
            ] {
                if schema.field_by_id(id).is_some()
                    && let Some(leaf) =
                        ArrowReader::parquet_row_lineage_leaf(&builder, id, positional)?
                {
                    mask.union(&ProjectionMask::leaves(builder.parquet_schema(), [leaf]));
                }
            }
            builder = builder.with_projection(mask);
        }
        if let Some(size) = batch_size {
            builder = builder.with_batch_size(size);
        }
        let selected_row_groups = match split {
            Some((start, length)) if start != 0 || length != 0 => Some(
                ArrowReader::filter_row_groups_by_byte_range(builder.metadata(), start, length)?,
            ),
            _ => None,
        };
        if let (Some(predicate), Some(schema)) = (filter, &projected_schema) {
            let options = ArrowReaderOptions::builder()
                .with_row_group_filtering_enabled(row_group_filtering_enabled)
                .with_row_selection_enabled(row_selection_enabled)
                .build();
            builder = ArrowReader::apply_parquet_predicate(
                builder,
                predicate,
                schema,
                &id_to_constant,
                positional,
                selected_row_groups,
                &options,
            )?;
        } else if let Some(groups) = selected_row_groups {
            builder = builder.with_row_groups(groups);
        }

        let transformer = projected_schema
            .map(|schema| RecordBatchTransformer::for_projection(schema, &id_to_constant))
            .transpose()?;
        // A physical leaf mask omits the virtual row number from the stream schema,
        // but the decoder still emits it. An unrestricted projection already includes it.
        let row_number = builder
            .schema()
            .fields()
            .last()
            .filter(|_| install_row_number)
            .cloned();
        let stream = builder.build()?;
        let mut source_schema = stream.schema().clone();
        if let Some(field) = row_number
            && source_schema.fields().last() != Some(&field)
        {
            let mut fields = source_schema.fields().to_vec();
            fields.push(field);
            source_schema = Arc::new(ArrowSchema::new(fields));
        }
        ArrowBatchReader::try_new(
            source_schema,
            stream.map(|batch| batch.map_err(Error::from)),
            transformer,
            engine_projection,
        )
    }
}

/// Opens single-file Parquet writers for Arrow record batches.
pub struct ParquetWriteBuilder;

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
    raw_properties: &HashMap<String, String>,
    metadata: &HashMap<String, String>,
    content: DataContentType,
    schema: SchemaRef,
) -> Result<ParquetWriterBuilder> {
    let mut effective = raw_properties.clone();
    if content != DataContentType::Data {
        for &(delete_key, data_key) in DELETE_PROPERTY_OVERRIDES {
            if let Some(val) = raw_properties.get(delete_key) {
                effective.insert(data_key.to_string(), val.clone());
            }
        }
    }

    let mut builder =
        ParquetWriterBuilder::from_table_properties(&TableProperties::new(&effective), schema)?;
    if !metadata.is_empty() {
        let mut kv: Vec<KeyValue> = metadata
            .iter()
            .map(|(k, v)| KeyValue::new(k.clone(), Some(v.clone())))
            .collect();
        kv.sort_by(|a, b| a.key.cmp(&b.key));
        builder = builder.with_key_value_metadata(kv);
    }

    Ok(builder)
}

impl FormatWriteBuilder for ParquetWriteBuilder {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;
    type Writer = ParquetFileAppender;

    async fn build(&self, mut context: WriterBuilderContext<Self::Schema>) -> Result<Self::Writer> {
        let content = context.content();
        let schema = match (content, context.schema().cloned()) {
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

        ensure_output_writable(context.output_file(), context.overwrite()).await?;
        let target_arrow_schema = Arc::new(schema_to_arrow_schema(&schema)?);
        let engine_schema = context.take_engine_schema();
        let builder =
            parquet_writer_builder(context.properties(), context.metadata(), content, schema)?;
        let (output_file, key_metadata) = context.into_output_file_with_key_metadata()?;
        let writer = builder.build_with_key_metadata(output_file, key_metadata)?;
        Ok(ParquetFileAppender {
            writer,
            target_arrow_schema,
            engine_schema,
            content,
        })
    }
}

/// Appends Arrow record batches to one Parquet file.
pub struct ParquetFileAppender {
    writer: ParquetWriter,
    target_arrow_schema: ArrowSchemaRef,
    engine_schema: Option<ArrowSchemaRef>,
    content: DataContentType,
}

impl FileAppender for ParquetFileAppender {
    type Data = RecordBatch;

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

    async fn close(self) -> Result<DataFileBuilder> {
        let mut builder = self.writer.close_file().await?;
        builder.content(self.content);
        Ok(builder)
    }
}

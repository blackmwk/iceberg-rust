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
//! use std::sync::Arc;
//!
//! use iceberg::formats::FormatModelRegistry;
//! use iceberg::table::Table;
//! use iceberg_format_parquet::ParquetFormatModel;
//!
//! let registry = FormatModelRegistry::new();
//! registry.register(Arc::new(ParquetFormatModel))?;
//! let table_builder = Table::builder().format_model_registry(registry);
//! # Ok::<(), iceberg::Error>(())
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef as ArrowSchemaRef;
use futures::StreamExt;
use iceberg::arrow::{
    ArrowReader, ArrowReaderOptions, ParquetReadOptions, RecordBatchTransformer,
    schema_to_arrow_schema,
};
use iceberg::encryption::{SecureKey, StandardKeyMetadata};
use iceberg::expr::BoundPredicate;
use iceberg::formats::arrow::{cast_batch_to_engine_projection, coerce_batch_to_arrow_schema};
use iceberg::formats::{
    BoxBatchStream, FileAppender, FormatModel, FormatReadBuilder, FormatWriteBuilder,
    ModelWriteBuilder, ReadBuilder, ensure_output_writable, resolve_encryption_key_metadata,
};
use iceberg::io::{InputFile, OutputFile};
use iceberg::metadata_columns::{RESERVED_FIELD_ID_POS, is_metadata_field};
use iceberg::spec::{
    DataContentType, DataFileBuilder, DataFileFormat, Literal, NameMapping, SchemaRef,
    TableProperties,
};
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

    fn format(&self) -> DataFileFormat {
        DataFileFormat::Parquet
    }

    fn supports_native_scan(&self) -> bool {
        true
    }

    fn read_builder(&self, input_file: InputFile) -> ReadBuilder<RecordBatch, ArrowSchemaRef> {
        ReadBuilder::new(Box::new(ParquetReadBuilder {
            input_file,
            split: None,
            projected_schema: None,
            engine_projection: None,
            filter: None,
            batch_size: None,
            id_to_constant: HashMap::new(),
            name_mapping: None,
            key_metadata: None,
            properties: HashMap::new(),
        }))
    }

    fn write_builder(
        &self,
        output_file: OutputFile,
    ) -> ModelWriteBuilder<RecordBatch, ArrowSchemaRef> {
        ModelWriteBuilder::new(Box::new(ParquetWriteBuilder {
            output_file,
            schema: None,
            engine_schema: None,
            content: DataContentType::Data,
            properties: HashMap::new(),
            metadata: HashMap::new(),
            overwrite: false,
            key_metadata: None,
            encryption_key: None,
            aad_prefix: None,
        }))
    }
}

struct ParquetReadBuilder {
    input_file: InputFile,
    split: Option<(u64, u64)>,
    projected_schema: Option<SchemaRef>,
    engine_projection: Option<ArrowSchemaRef>,
    filter: Option<BoundPredicate>,
    batch_size: Option<usize>,
    id_to_constant: HashMap<i32, Literal>,
    name_mapping: Option<Arc<NameMapping>>,
    key_metadata: Option<Vec<u8>>,
    properties: HashMap<String, String>,
}

#[async_trait::async_trait]
impl FormatReadBuilder for ParquetReadBuilder {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;

    fn split(&mut self, start: u64, length: u64) {
        self.split = Some((start, length));
    }

    fn project(&mut self, schema: SchemaRef) {
        self.projected_schema = Some(schema);
    }

    fn engine_projection(&mut self, schema: ArrowSchemaRef) {
        self.engine_projection = Some(schema);
    }

    fn filter(&mut self, predicate: BoundPredicate) {
        self.filter = Some(predicate);
    }

    fn set(&mut self, key: String, value: String) {
        self.properties.insert(key, value);
    }

    fn batch_size(&mut self, batch_size: usize) {
        self.batch_size = Some(batch_size);
    }

    fn id_to_constant(&mut self, constants: HashMap<i32, Literal>) {
        self.id_to_constant.extend(constants);
    }

    fn name_mapping(&mut self, name_mapping: Arc<NameMapping>) {
        self.name_mapping = Some(name_mapping);
    }

    fn key_metadata(&mut self, key_metadata: Vec<u8>) {
        self.key_metadata = Some(key_metadata);
    }

    async fn build(self: Box<Self>) -> Result<BoxBatchStream<RecordBatch>> {
        let Self {
            input_file,
            projected_schema,
            split,
            engine_projection,
            name_mapping,
            key_metadata,
            filter,
            batch_size,
            properties,
            id_to_constant,
        } = *self;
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
            key_metadata.as_deref(),
        )
        .await?;

        let data_field_ids: Vec<_> = projected_schema
            .iter()
            .flat_map(|schema| schema.as_struct().fields())
            .map(|field| field.id)
            .filter(|id| !is_metadata_field(*id) && !id_to_constant.contains_key(id))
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
            let mask = if data_field_ids.is_empty() {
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

        let mut transformer = projected_schema
            .map(|schema| RecordBatchTransformer::for_projection(schema, &id_to_constant))
            .transpose()?;
        let stream = builder.build()?.map(move |batch| {
            let batch = batch?;
            let batch = match &mut transformer {
                Some(transformer) => transformer.process_record_batch(batch)?,
                None => batch,
            };
            match &engine_projection {
                Some(projection) => cast_batch_to_engine_projection(batch, projection),
                None => Ok(batch),
            }
        });

        Ok(Box::pin(stream))
    }
}

struct ParquetWriteBuilder {
    output_file: OutputFile,
    schema: Option<SchemaRef>,
    engine_schema: Option<ArrowSchemaRef>,
    content: DataContentType,
    properties: HashMap<String, String>,
    metadata: HashMap<String, String>,
    overwrite: bool,
    key_metadata: Option<StandardKeyMetadata>,
    encryption_key: Option<SecureKey>,
    aad_prefix: Option<Box<[u8]>>,
}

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

#[async_trait::async_trait]
impl FormatWriteBuilder for ParquetWriteBuilder {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;

    fn schema(&mut self, schema: SchemaRef) {
        self.schema = Some(schema);
    }

    fn engine_schema(&mut self, schema: ArrowSchemaRef) {
        self.engine_schema = Some(schema);
    }

    fn content(&mut self, content: DataContentType) {
        self.content = content;
    }

    fn set(&mut self, key: String, value: String) {
        self.properties.insert(key, value);
    }

    fn meta(&mut self, key: String, value: String) {
        self.metadata.insert(key, value);
    }

    fn overwrite(&mut self) {
        self.overwrite = true;
    }

    fn key_metadata(&mut self, key_metadata: StandardKeyMetadata) {
        self.key_metadata = Some(key_metadata);
    }

    fn file_encryption_key(&mut self, encryption_key: SecureKey) {
        self.encryption_key = Some(encryption_key);
    }

    fn aad_prefix(&mut self, aad_prefix: Box<[u8]>) {
        self.aad_prefix = Some(aad_prefix);
    }

    async fn build(self: Box<Self>) -> Result<Box<dyn FileAppender<Data = RecordBatch>>> {
        let schema = match (self.content, self.schema) {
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

        ensure_output_writable(&self.output_file, self.overwrite).await?;
        let key_metadata = resolve_encryption_key_metadata(
            self.key_metadata,
            self.encryption_key,
            self.aad_prefix,
        )?;
        let target_arrow_schema = Arc::new(schema_to_arrow_schema(&schema)?);
        let writer =
            parquet_writer_builder(&self.properties, &self.metadata, self.content, schema)?
                .build_with_key_metadata(self.output_file, key_metadata)?;
        Ok(Box::new(ParquetFileAppender {
            writer,
            target_arrow_schema,
            engine_schema: self.engine_schema,
            content: self.content,
        }))
    }
}

struct ParquetFileAppender {
    writer: ParquetWriter,
    target_arrow_schema: ArrowSchemaRef,
    engine_schema: Option<ArrowSchemaRef>,
    content: DataContentType,
}

#[async_trait::async_trait]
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

    async fn close(self: Box<Self>) -> Result<DataFileBuilder> {
        let mut builder = self.writer.close_file().await?;
        builder.content(self.content);
        Ok(builder)
    }
}

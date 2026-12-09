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

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{DataType, Field, SchemaRef as ArrowSchemaRef};
use futures::{StreamExt, TryStreamExt};
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::arrow::{
    AsyncArrowWriter, PARQUET_FIELD_ID_META_KEY, ParquetRecordBatchStreamBuilder, ProjectionMask,
    RowNumber,
};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::{CdcOptions, WriterProperties};

use super::arrow_utils::{
    apply_id_to_constant, cast_batch_to_engine_projection, coerce_batch_to_arrow_schema,
    ensure_output_writable, resolve_encryption_key_metadata,
};
use super::{
    BoxBatchStream, FileAppender, FormatModel, FormatReadBuilder, FormatWriteBuilder,
    ModelWriteBuilder, ReadBuilder,
};
use crate::arrow::int96::coerce_int96_timestamps;
use crate::arrow::reader::ParquetReadOptions;
use crate::arrow::record_batch_transformer::RecordBatchTransformerBuilder;
use crate::arrow::{
    ArrowFileReader, ArrowReader, FieldMatchMode, NanValueCountVisitor, schema_to_arrow_schema,
};
use crate::encryption::{SecureKey, StandardKeyMetadata};
use crate::error::invalid_data;
use crate::expr::BoundPredicate;
use crate::io::{FileMetadata, InputFile, OutputFile};
use crate::metadata_columns::{
    RESERVED_COL_NAME_POS, RESERVED_FIELD_ID_DELETE_FILE_PATH, RESERVED_FIELD_ID_POS,
    is_metadata_field,
};
use crate::spec::{
    DataContentType, DataFileBuilder, DataFileFormat, Literal, NameMapping, SchemaRef,
    TableProperties,
};
use crate::writer::base_writer::position_delete_writer::{
    position_delete_schema, validate_position_delete_batch,
};
use crate::writer::file_writer::ParquetWriter;
use crate::writer::file_writer::parquet_writer::{
    AsyncFileWriter, parquet_compression, resolve_writer_properties,
};
use crate::{Error, ErrorKind, Result};

/// Built-in [`FormatModel`] for reading and writing Parquet files as Arrow [`RecordBatch`]es.
#[derive(Clone, Debug, Default)]
pub struct ParquetFormatModel;

impl ParquetFormatModel {
    /// Creates a new [`ParquetFormatModel`].
    pub fn new() -> Self {
        Self
    }
}

impl FormatModel<RecordBatch, ArrowSchemaRef> for ParquetFormatModel {
    fn format(&self) -> DataFileFormat {
        DataFileFormat::Parquet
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
impl FormatReadBuilder<RecordBatch, ArrowSchemaRef> for ParquetReadBuilder {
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
        let file_meta = self.input_file.metadata().await?;
        let file_read = self.input_file.reader().await?;

        let row_group_filtering_enabled = self
            .properties
            .get("iceberg.parquet.row-group-filtering-enabled")
            .and_then(|v| v.parse::<bool>().ok())
            .unwrap_or(true);
        let row_selection_enabled = self
            .properties
            .get("iceberg.parquet.row-selection-enabled")
            .and_then(|v| v.parse::<bool>().ok())
            .unwrap_or(false);
        let batch_size = self.batch_size.or_else(|| {
            self.properties
                .get("read.parquet.vectorization.batch-size")
                .and_then(|v| v.parse::<usize>().ok())
        });

        let mut parquet_read_options = ParquetReadOptions::default();
        if row_selection_enabled && self.filter.is_some() {
            parquet_read_options = parquet_read_options.with_preload_page_index(true);
        }

        let mut file_reader = ArrowFileReader::new(
            FileMetadata {
                size: file_meta.size,
            },
            file_read,
        )
        .with_parquet_read_options(parquet_read_options);

        let arrow_reader_options =
            ArrowReader::build_arrow_reader_options(self.key_metadata.as_deref())?;
        let arrow_metadata =
            ArrowReaderMetadata::load_async(&mut file_reader, arrow_reader_options)
                .await
                .map_err(|e| {
                    Error::new(ErrorKind::DataInvalid, "Failed to load Parquet metadata")
                        .with_source(e)
                })?;

        let missing_field_ids = arrow_metadata
            .schema()
            .fields()
            .iter()
            .next()
            .is_some_and(|f| f.metadata().get(PARQUET_FIELD_ID_META_KEY).is_none());
        let use_position_fallback = missing_field_ids && self.name_mapping.is_none();

        let Some(projected_schema) = self.projected_schema else {
            let coerced_lists = crate::arrow::reader::coerce_list_layouts(arrow_metadata.schema());
            let file_schema = coerced_lists.as_ref().unwrap_or(arrow_metadata.schema());
            let arrow_metadata = if missing_field_ids {
                let mapped = if let Some(nm) = &self.name_mapping {
                    crate::arrow::reader::apply_name_mapping_to_arrow_schema(
                        Arc::clone(file_schema),
                        nm,
                    )?
                } else {
                    crate::arrow::reader::add_fallback_field_ids_to_arrow_schema(file_schema)
                };
                ArrowReaderMetadata::try_new(
                    Arc::clone(arrow_metadata.metadata()),
                    ArrowReaderOptions::new().with_schema(mapped),
                )
                .map_err(|e| {
                    Error::new(
                        ErrorKind::Unexpected,
                        "Failed to configure Parquet metadata",
                    )
                    .with_source(e)
                })?
            } else if let Some(coerced) = coerced_lists {
                ArrowReaderMetadata::try_new(
                    Arc::clone(arrow_metadata.metadata()),
                    ArrowReaderOptions::new().with_schema(coerced),
                )
                .map_err(|e| {
                    Error::new(
                        ErrorKind::Unexpected,
                        "Failed to configure Parquet metadata",
                    )
                    .with_source(e)
                })?
            } else {
                arrow_metadata
            };

            let mut builder =
                ParquetRecordBatchStreamBuilder::new_with_metadata(file_reader, arrow_metadata);
            if let Some((start, length)) = self.split
                && (start != 0 || length != 0)
            {
                let rg = ArrowReader::filter_row_groups_by_byte_range(
                    builder.metadata(),
                    start,
                    length,
                )?;
                builder = builder.with_row_groups(rg);
            }
            if let Some(bs) = batch_size {
                builder = builder.with_batch_size(bs);
            }
            let engine_projection = self.engine_projection;
            let stream = builder
                .build()
                .map_err(|e| -> Error { e.into() })?
                .map_err(|e| -> Error { e.into() })
                .map(move |batch| {
                    let batch = batch?;
                    match &engine_projection {
                        Some(ep) => cast_batch_to_engine_projection(batch, ep),
                        None => Ok(batch),
                    }
                });
            return Ok(Box::pin(stream));
        };

        let projected_field_ids: Vec<i32> = projected_schema
            .as_struct()
            .fields()
            .iter()
            .map(|f| f.id)
            .collect();
        let project_pos = projected_field_ids.contains(&RESERVED_FIELD_ID_POS);
        let data_field_ids: Vec<i32> = projected_field_ids
            .iter()
            .copied()
            .filter(|id| !is_metadata_field(*id) && !self.id_to_constant.contains_key(id))
            .collect();
        let install_row_number = project_pos || data_field_ids.is_empty();

        let coerced_lists = crate::arrow::reader::coerce_list_layouts(arrow_metadata.schema());
        let file_schema = coerced_lists.as_ref().unwrap_or(arrow_metadata.schema());
        let arrow_schema = if missing_field_ids {
            let schema = if let Some(nm) = &self.name_mapping {
                crate::arrow::reader::apply_name_mapping_to_arrow_schema(
                    Arc::clone(file_schema),
                    nm,
                )?
            } else {
                crate::arrow::reader::add_fallback_field_ids_to_arrow_schema(file_schema)
            };
            coerce_int96_timestamps(&schema, &projected_schema, arrow_metadata.parquet_schema())?
                .unwrap_or(schema)
        } else if let Some(coerced) = coerce_int96_timestamps(
            file_schema,
            &projected_schema,
            arrow_metadata.parquet_schema(),
        )? {
            coerced
        } else if coerced_lists.is_some() || install_row_number {
            Arc::clone(file_schema)
        } else {
            Arc::clone(arrow_metadata.schema())
        };

        let mut options = ArrowReaderOptions::new().with_schema(arrow_schema);
        if install_row_number {
            let row_number_field = Arc::new(
                Field::new(RESERVED_COL_NAME_POS, DataType::Int64, false)
                    .with_metadata(HashMap::from([(
                        PARQUET_FIELD_ID_META_KEY.to_string(),
                        RESERVED_FIELD_ID_POS.to_string(),
                    )]))
                    .with_extension_type(RowNumber),
            );
            options = options.with_virtual_columns(vec![row_number_field])?;
        }
        let arrow_metadata =
            ArrowReaderMetadata::try_new(Arc::clone(arrow_metadata.metadata()), options).map_err(
                |e| {
                    Error::new(
                        ErrorKind::Unexpected,
                        "Failed to create ArrowReaderMetadata for ParquetReadBuilder",
                    )
                    .with_source(e)
                },
            )?;

        let mut builder =
            ParquetRecordBatchStreamBuilder::new_with_metadata(file_reader, arrow_metadata);

        let mut projection_mask = ArrowReader::get_arrow_projection_mask(
            &data_field_ids,
            &projected_schema,
            builder.parquet_schema(),
            builder.schema(),
            use_position_fallback,
        )?;
        if data_field_ids.is_empty() && install_row_number {
            projection_mask = ProjectionMask::none(builder.parquet_schema().num_columns());
        }
        builder = builder.with_projection(projection_mask);

        if let Some(bs) = batch_size {
            builder = builder.with_batch_size(bs);
        }

        let mut selected_row_groups = None;
        let mut row_selection = None;

        if let Some((start, length)) = self.split
            && (start != 0 || length != 0)
        {
            selected_row_groups = Some(ArrowReader::filter_row_groups_by_byte_range(
                builder.metadata(),
                start,
                length,
            )?);
        }

        if let Some(predicate) = self.filter {
            let predicate = predicate.rewrite_not();
            let (iceberg_field_ids, field_id_map) = ArrowReader::build_field_id_set_and_map(
                builder.parquet_schema(),
                builder.schema(),
                &predicate,
                use_position_fallback,
            )?;
            let predicate = crate::arrow::reader::residual_for_missing_fields_with_constants(
                predicate,
                &iceberg_field_ids,
                &field_id_map,
                &projected_schema,
                &self.id_to_constant,
            )?;
            let row_filter = ArrowReader::get_row_filter(
                &predicate,
                builder.parquet_schema(),
                &iceberg_field_ids,
                &field_id_map,
                &projected_schema,
            )?;
            builder = builder.with_row_filter(row_filter);

            if row_group_filtering_enabled {
                let candidates: Cow<'_, [usize]> = match selected_row_groups.as_deref() {
                    Some(indices) => Cow::Borrowed(indices),
                    None => Cow::Owned((0..builder.metadata().num_row_groups()).collect()),
                };
                selected_row_groups = Some(ArrowReader::get_selected_row_group_indices(
                    &predicate,
                    builder.metadata(),
                    &field_id_map,
                    &projected_schema,
                    candidates.as_ref(),
                )?);
            }

            if row_selection_enabled {
                row_selection = ArrowReader::get_row_selection_for_filter_predicate(
                    &predicate,
                    builder.metadata(),
                    &selected_row_groups,
                    &field_id_map,
                    &projected_schema,
                )?;
            }
        }

        if let Some(rs) = row_selection {
            builder = builder.with_row_selection(rs);
        }
        if let Some(rgs) = selected_row_groups {
            builder = builder.with_row_groups(rgs);
        }

        let mut transformer_builder =
            RecordBatchTransformerBuilder::new(projected_schema.clone(), &projected_field_ids);
        transformer_builder =
            apply_id_to_constant(transformer_builder, &projected_schema, &self.id_to_constant)?;
        if project_pos {
            transformer_builder = transformer_builder.with_virtual_field(RESERVED_FIELD_ID_POS);
        }
        let mut transformer = transformer_builder.build();
        let engine_projection = self.engine_projection;

        let stream = builder
            .build()
            .map_err(|e| -> Error { e.into() })?
            .map(move |batch| {
                let batch = batch.map_err(|e| -> Error { e.into() })?;
                let batch = transformer.process_record_batch(batch)?;
                match &engine_projection {
                    Some(ep) => cast_batch_to_engine_projection(batch, ep),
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

fn build_parquet_writer_properties(
    raw_properties: &HashMap<String, String>,
    metadata: &HashMap<String, String>,
    content: DataContentType,
    schema: &SchemaRef,
    key_metadata: Option<&StandardKeyMetadata>,
) -> Result<WriterProperties> {
    let mut effective = raw_properties.clone();
    if content != DataContentType::Data {
        for &(delete_key, data_key) in DELETE_PROPERTY_OVERRIDES {
            if let Some(val) = raw_properties.get(delete_key) {
                effective.insert(data_key.to_string(), val.clone());
            }
        }
    }

    let table_props = TableProperties::new(&effective);
    let cdc = if table_props.cdc_enabled()? {
        Some(CdcOptions {
            min_chunk_size: table_props.cdc_min_chunk_size()?,
            max_chunk_size: table_props.cdc_max_chunk_size()?,
            norm_level: table_props.cdc_norm_level()?,
        })
    } else {
        None
    };
    let compression = parquet_compression(table_props.parquet_compression_codec()?)?;

    let mut builder = WriterProperties::builder()
        .set_content_defined_chunking(cdc)
        .set_compression(compression)
        .set_max_row_group_bytes(Some(table_props.parquet_row_group_size_bytes()?))
        .set_data_page_size_limit(table_props.parquet_page_size_bytes()?)
        .set_data_page_row_count_limit(table_props.parquet_page_row_limit()?)
        .set_dictionary_page_size_limit(table_props.parquet_dict_size_bytes()?);

    if schema
        .field_by_id(RESERVED_FIELD_ID_DELETE_FILE_PATH)
        .is_some()
    {
        builder = builder.set_statistics_truncate_length(None);
    }

    if !metadata.is_empty() {
        let mut kv: Vec<KeyValue> = metadata
            .iter()
            .map(|(k, v)| KeyValue::new(k.clone(), Some(v.clone())))
            .collect();
        kv.sort_by(|a, b| a.key.cmp(&b.key));
        builder = builder.set_key_value_metadata(Some(kv));
    }

    resolve_writer_properties(builder.build(), key_metadata)
}

#[async_trait::async_trait]
impl FormatWriteBuilder<RecordBatch, ArrowSchemaRef> for ParquetWriteBuilder {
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

    async fn build(self: Box<Self>) -> Result<Box<dyn FileAppender<RecordBatch>>> {
        let schema = match (self.content, self.schema) {
            (DataContentType::PositionDeletes, None) => position_delete_schema(),
            (DataContentType::PositionDeletes, Some(s)) => {
                if s.as_struct() != position_delete_schema().as_struct() {
                    return Err(invalid_data!(
                        "Position deletes require the canonical (file_path, pos) schema"
                    ));
                }
                s
            }
            (_, Some(s)) => s,
            (_, None) => {
                return Err(invalid_data!(
                    "Schema must be set before building Parquet writer"
                ));
            }
        };

        ensure_output_writable(&self.output_file, self.overwrite).await?;
        let key_metadata = resolve_encryption_key_metadata(
            self.key_metadata,
            self.encryption_key,
            self.aad_prefix,
        )?;
        let writer_properties = build_parquet_writer_properties(
            &self.properties,
            &self.metadata,
            self.content,
            &schema,
            key_metadata.as_ref(),
        )?;
        let target_arrow_schema = Arc::new(schema_to_arrow_schema(&schema)?);

        Ok(Box::new(ParquetFileAppender {
            output_file: self.output_file,
            schema,
            target_arrow_schema,
            engine_schema: self.engine_schema,
            content: self.content,
            writer_properties,
            inner_writer: None,
            current_row_num: 0,
            nan_value_count_visitor: NanValueCountVisitor::new_with_match_mode(FieldMatchMode::Id),
            key_metadata,
        }))
    }
}

struct ParquetFileAppender {
    output_file: OutputFile,
    schema: SchemaRef,
    target_arrow_schema: ArrowSchemaRef,
    engine_schema: Option<ArrowSchemaRef>,
    content: DataContentType,
    writer_properties: WriterProperties,
    inner_writer: Option<AsyncArrowWriter<AsyncFileWriter>>,
    current_row_num: usize,
    nan_value_count_visitor: NanValueCountVisitor,
    key_metadata: Option<StandardKeyMetadata>,
}

impl ParquetFileAppender {
    async fn ensure_writer(&mut self) -> Result<&mut AsyncArrowWriter<AsyncFileWriter>> {
        if self.inner_writer.is_none() {
            let file_write = self.output_file.writer().await?;
            let async_writer = AsyncFileWriter::new(file_write);
            let writer = AsyncArrowWriter::try_new(
                async_writer,
                self.target_arrow_schema.clone(),
                Some(self.writer_properties.clone()),
            )
            .map_err(|err| {
                Error::new(ErrorKind::Unexpected, "Failed to build Parquet writer").with_source(err)
            })?;
            self.inner_writer = Some(writer);
        }
        Ok(self
            .inner_writer
            .as_mut()
            .expect("writer initialized above"))
    }
}

#[async_trait::async_trait]
impl FileAppender<RecordBatch> for ParquetFileAppender {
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

        self.current_row_num += coerced.num_rows();
        self.nan_value_count_visitor
            .compute(self.schema.clone(), coerced.as_ref().clone())?;

        let writer = self.ensure_writer().await?;
        writer.write(coerced.as_ref()).await.map_err(|err| {
            Error::new(ErrorKind::Unexpected, "Failed to write Parquet batch").with_source(err)
        })
    }

    fn current_row_num(&self) -> usize {
        self.current_row_num
    }

    fn current_written_size(&self) -> usize {
        self.inner_writer
            .as_ref()
            .map_or(0, |w| w.bytes_written() + w.in_progress_size())
    }

    async fn close(mut self: Box<Self>) -> Result<DataFileBuilder> {
        self.ensure_writer().await?;
        let mut writer = self.inner_writer.take().expect("writer initialized above");
        let metadata = writer.finish().await.map_err(|err| {
            Error::new(ErrorKind::Unexpected, "Failed to finish Parquet writer").with_source(err)
        })?;
        let written_size = writer.bytes_written();
        let mut builder = ParquetWriter::parquet_to_data_file_builder(
            self.schema,
            Arc::new(metadata),
            written_size,
            self.output_file.location().to_string(),
            self.nan_value_count_visitor.nan_value_counts,
            self.key_metadata,
        )?;
        builder.content(self.content);
        Ok(builder)
    }
}

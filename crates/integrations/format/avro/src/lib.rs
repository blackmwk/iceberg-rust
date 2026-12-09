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

//! Avro file format model for Apache Iceberg.
//!
//! Register [`AvroFormatModel`] with a table's format registry.
//!
//! ```
//! use std::sync::Arc;
//!
//! use iceberg::formats::FormatModelRegistry;
//! use iceberg::table::Table;
//! use iceberg_format_avro::AvroFormatModel;
//!
//! let registry = FormatModelRegistry::new();
//! registry.register(Arc::new(AvroFormatModel))?;
//! let table_builder = Table::builder().format_model_registry(registry);
//! # Ok::<(), iceberg::Error>(())
//! ```

use std::collections::{BTreeMap, HashMap};
use std::io::{Cursor, Write};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{TimestampMicrosecondType, TimestampNanosecondType};
use arrow_array::{
    Array, ArrayRef, Int64Array, ListArray, MapArray, RecordBatch, RecordBatchOptions, StructArray,
};
use arrow_avro::compression::{CODEC_METADATA_KEY, CompressionCodec as AvroCompressionCodec};
use arrow_avro::errors::AvroError;
use arrow_avro::reader::ReaderBuilder as AvroReaderBuilder;
use arrow_avro::schema::SCHEMA_METADATA_KEY;
use arrow_avro::writer::format::AvroFormat;
use arrow_avro::writer::{Writer as ArrowAvroWriter, WriterBuilder as AvroWriterBuilder};
use arrow_schema::{
    DataType, Field, FieldRef, Fields, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef, TimeUnit,
};
use bytes::Bytes;
use iceberg::arrow::{DEFAULT_MAP_FIELD_NAME, RecordBatchTransformer, schema_to_arrow_schema};
use iceberg::avro::schema_to_avro_schema;
use iceberg::encryption::{
    EncryptedInputFile, EncryptedOutputFile, SecureKey, StandardKeyMetadata,
};
use iceberg::formats::arrow::{
    FIELD_ID_META_KEY, assign_field_ids, cast_batch_to_engine_projection,
    coerce_batch_to_arrow_schema,
};
use iceberg::formats::{
    BoxBatchStream, FileAppender, FormatModel, FormatReadBuilder, FormatWriteBuilder,
    ModelWriteBuilder, ReadBuilder, ensure_output_writable, resolve_encryption_key_metadata,
};
use iceberg::io::{InputFile, OutputFile};
use iceberg::metadata_columns::{
    RESERVED_COL_NAME_POS, RESERVED_FIELD_ID_DELETE_FILE_PATH, RESERVED_FIELD_ID_POS,
};
use iceberg::spec::{
    DataContentType, DataFileBuilder, DataFileFormat, Datum, Literal, NameMapping, PrimitiveType,
    Schema, SchemaRef, Struct, Type,
};
use iceberg::writer::base_writer::position_delete_writer::{
    position_delete_schema, validate_position_delete_batch,
};
use iceberg::{Error, ErrorKind, Result};
use rand::RngCore;
use serde_json::Value as JsonValue;

const OCF_MAGIC: &[u8; 4] = b"Obj\x01";
const OCF_SYNC_SIZE: usize = 16;
const OCF_META_PREFIX: &str = "__iceberg.ocf.meta.";
const PROPERTY_AVRO_COMPRESSION: &str = "write.avro.compression-codec";
const PROPERTY_DELETE_AVRO_COMPRESSION: &str = "write.delete.avro.compression-codec";

/// [`FormatModel`] for reading and writing Avro Object Container Files as Arrow [`RecordBatch`]es.
#[derive(Clone, Debug, Default)]
pub struct AvroFormatModel;

impl AvroFormatModel {
    /// Creates a new [`AvroFormatModel`].
    pub fn new() -> Self {
        Self
    }
}

impl FormatModel for AvroFormatModel {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;

    fn format(&self) -> DataFileFormat {
        DataFileFormat::Avro
    }

    fn read_builder(&self, input_file: InputFile) -> ReadBuilder<RecordBatch, ArrowSchemaRef> {
        ReadBuilder::new(Box::new(AvroReadBuilder {
            input_file,
            split: None,
            projected_schema: None,
            engine_projection: None,
            batch_size: None,
            id_to_constant: HashMap::new(),
            name_mapping: None,
            key_metadata: None,
        }))
    }

    fn write_builder(
        &self,
        output_file: OutputFile,
    ) -> ModelWriteBuilder<RecordBatch, ArrowSchemaRef> {
        ModelWriteBuilder::new(Box::new(AvroWriteBuilder {
            output_file,
            schema: None,
            engine_schema: None,
            content: DataContentType::Data,
            properties: HashMap::new(),
            metadata: BTreeMap::new(),
            overwrite: false,
            key_metadata: None,
            encryption_key: None,
            aad_prefix: None,
        }))
    }
}

struct AvroReadBuilder {
    input_file: InputFile,
    split: Option<(u64, u64)>,
    projected_schema: Option<SchemaRef>,
    engine_projection: Option<ArrowSchemaRef>,
    batch_size: Option<usize>,
    id_to_constant: HashMap<i32, Literal>,
    name_mapping: Option<Arc<NameMapping>>,
    key_metadata: Option<Vec<u8>>,
}

#[async_trait::async_trait]
impl FormatReadBuilder for AvroReadBuilder {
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
            split,
            projected_schema,
            engine_projection,
            batch_size,
            id_to_constant,
            name_mapping,
            key_metadata,
        } = *self;

        let raw_bytes = match key_metadata {
            Some(km_bytes) => {
                let km = StandardKeyMetadata::decode(&km_bytes)?;
                let encrypted_in = EncryptedInputFile::new(input_file, km);
                encrypted_in.read().await?
            }
            None => input_file.read().await?,
        };

        let (ocf_bytes, mut current_row_pos) = match split {
            Some((start, length)) if start != 0 || length != 0 => {
                slice_ocf_by_byte_range(&raw_bytes, start, length)?
            }
            _ => (raw_bytes, 0i64),
        };

        let mut reader_builder = AvroReaderBuilder::new();
        if let Some(bs) = batch_size {
            reader_builder = reader_builder.with_batch_size(bs);
        }
        let mut reader = reader_builder.build(Cursor::new(ocf_bytes)).map_err(|e| {
            Error::new(ErrorKind::DataInvalid, "Failed to open Avro OCF reader").with_source(e)
        })?;

        let avro_schema: JsonValue =
            serde_json::from_slice(reader.avro_header().get(SCHEMA_METADATA_KEY).ok_or_else(
                || {
                    Error::new(
                        ErrorKind::DataInvalid,
                        "Avro OCF file has no avro.schema header",
                    )
                },
            )?)?;

        let has_field_ids = avro_json_has_field_ids(&avro_schema);

        let (mut transformer, project_pos) = if let Some(proj) = &projected_schema {
            let project_pos = proj.field_by_id(RESERVED_FIELD_ID_POS).is_some();
            (
                Some(RecordBatchTransformer::for_projection(
                    proj.clone(),
                    &id_to_constant,
                )?),
                project_pos,
            )
        } else {
            (None, false)
        };

        let stream = futures::stream::iter(std::iter::from_fn(move || {
            let next_item = reader.next()?;
            let result = (|| -> Result<RecordBatch> {
                let raw_batch = next_item.map_err(|e| {
                    Error::new(ErrorKind::DataInvalid, "Failed to decode Avro batch").with_source(e)
                })?;
                let num_rows = raw_batch.num_rows();
                let batch_start_pos = current_row_pos;
                current_row_pos += num_rows as i64;

                let mut hydrated = rehydrate_avro_batch(
                    raw_batch,
                    &avro_schema,
                    has_field_ids,
                    name_mapping.as_deref(),
                    projected_schema.as_deref(),
                    &id_to_constant,
                )?;

                if project_pos {
                    hydrated = append_pos_column(hydrated, batch_start_pos)?;
                }

                let transformed = match &mut transformer {
                    Some(t) => t.process_record_batch(hydrated)?,
                    None => hydrated,
                };

                match &engine_projection {
                    Some(ep) => cast_batch_to_engine_projection(transformed, ep),
                    None => Ok(transformed),
                }
            })();
            Some(result)
        }));

        Ok(Box::pin(stream))
    }
}

fn non_null_avro_branch(avro_type: &JsonValue) -> &JsonValue {
    match avro_type.as_array().map(Vec::as_slice) {
        Some([JsonValue::String(null), branch] | [branch, JsonValue::String(null)])
            if null == "null" =>
        {
            branch
        }
        _ => avro_type,
    }
}

fn avro_json_has_field_ids(avro_schema: &JsonValue) -> bool {
    avro_schema["fields"]
        .as_array()
        .and_then(|fields| fields.first())
        .is_some_and(|f| f.get("field-id").and_then(JsonValue::as_i64).is_some())
}

fn rehydrate_avro_batch(
    batch: RecordBatch,
    avro_schema: &JsonValue,
    has_field_ids: bool,
    name_mapping: Option<&NameMapping>,
    projected_schema: Option<&Schema>,
    id_to_constant: &HashMap<i32, Literal>,
) -> Result<RecordBatch> {
    let num_rows = batch.num_rows();
    let struct_arr = StructArray::from(batch);
    let hydrated_struct =
        rehydrate_struct(&struct_arr, avro_schema, has_field_ids, projected_schema)?;

    let mut schema: ArrowSchemaRef = Arc::new(ArrowSchema::new(hydrated_struct.fields().clone()));
    if !has_field_ids {
        schema = assign_field_ids(schema, name_mapping)?;
    }

    let mut fields: Vec<FieldRef> = schema.fields().to_vec();
    let mut columns: Vec<ArrayRef> = hydrated_struct.columns().to_vec();

    if !id_to_constant.is_empty() {
        let mut kept_fields = Vec::with_capacity(fields.len());
        let mut kept_cols = Vec::with_capacity(columns.len());
        for (field, col) in fields.into_iter().zip(columns) {
            let dominated_by_constant = field
                .metadata()
                .get(FIELD_ID_META_KEY)
                .and_then(|v| v.parse::<i32>().ok())
                .is_some_and(|id| id_to_constant.contains_key(&id));
            if !dominated_by_constant {
                kept_fields.push(field);
                kept_cols.push(col);
            }
        }
        fields = kept_fields;
        columns = kept_cols;
    }

    let final_schema = Arc::new(ArrowSchema::new(fields));
    let options = RecordBatchOptions::new().with_row_count(Some(num_rows));
    RecordBatch::try_new_with_options(final_schema, columns, &options).map_err(|e| {
        Error::new(
            ErrorKind::DataInvalid,
            format!("Failed to construct Avro RecordBatch: {e}"),
        )
    })
}

fn rehydrate_struct(
    struct_arr: &StructArray,
    avro_record: &JsonValue,
    has_field_ids: bool,
    projected_schema: Option<&Schema>,
) -> Result<StructArray> {
    let avro_fields = avro_record["fields"].as_array().ok_or_else(|| {
        Error::new(
            ErrorKind::DataInvalid,
            format!("Expected Avro record schema, got {avro_record}"),
        )
    })?;

    let mut new_fields = Vec::with_capacity(struct_arr.fields().len());
    let mut new_cols = Vec::with_capacity(struct_arr.num_columns());

    for (idx, (arrow_field, col)) in struct_arr
        .fields()
        .iter()
        .zip(struct_arr.columns())
        .enumerate()
    {
        let avro_field = avro_fields.get(idx).ok_or_else(|| {
            Error::new(
                ErrorKind::DataInvalid,
                format!("Avro record field count mismatch at index {idx}"),
            )
        })?;
        let field_id = avro_field["field-id"].as_i64().map(|v| v as i32);
        let branch = non_null_avro_branch(&avro_field["type"]);
        let target_iceberg_type = field_id
            .and_then(|id| projected_schema.and_then(|s| s.field_by_id(id)))
            .map(|f| f.field_type.as_ref());

        let (updated_field, updated_col) = rehydrate_field_and_array(
            arrow_field,
            col,
            branch,
            field_id,
            has_field_ids,
            projected_schema,
            target_iceberg_type,
        )?;
        new_fields.push(Arc::new(updated_field));
        new_cols.push(updated_col);
    }

    StructArray::try_new_with_length(
        Fields::from(new_fields),
        new_cols,
        struct_arr.nulls().cloned(),
        struct_arr.len(),
    )
    .map_err(|e| {
        Error::new(
            ErrorKind::DataInvalid,
            format!("Failed to rebuild hydrated Avro StructArray: {e}"),
        )
    })
}

fn with_optional_field_id(mut field: Field, field_id: Option<i32>) -> Field {
    if let Some(id) = field_id {
        let mut md = field.metadata().clone();
        md.insert(FIELD_ID_META_KEY.to_string(), id.to_string());
        field = field.with_metadata(md);
    }
    field
}

fn rehydrate_field_and_array(
    arrow_field: &Field,
    array: &ArrayRef,
    avro_branch: &JsonValue,
    field_id: Option<i32>,
    has_field_ids: bool,
    projected_schema: Option<&Schema>,
    target_iceberg_type: Option<&Type>,
) -> Result<(Field, ArrayRef)> {
    if avro_branch["type"].as_str() == Some("array")
        && avro_branch["logicalType"].as_str() == Some("map")
    {
        let list = array.as_list_opt::<i32>().ok_or_else(|| {
            Error::new(
                ErrorKind::DataInvalid,
                "Expected ListArray for Avro logical map",
            )
        })?;
        let kv_struct = list.values().as_struct_opt().ok_or_else(|| {
            Error::new(
                ErrorKind::DataInvalid,
                "Expected StructArray inside Avro logical map",
            )
        })?;
        let hydrated_kv = rehydrate_struct(
            kv_struct,
            non_null_avro_branch(&avro_branch["items"]),
            has_field_ids,
            projected_schema,
        )?;
        let entries_field = Arc::new(Field::new(
            DEFAULT_MAP_FIELD_NAME,
            DataType::Struct(hydrated_kv.fields().clone()),
            false,
        ));
        let map_arr = MapArray::try_new(
            entries_field.clone(),
            list.offsets().clone(),
            hydrated_kv,
            list.nulls().cloned(),
            false,
        )
        .map_err(|e| {
            Error::new(
                ErrorKind::DataInvalid,
                format!("Failed to build MapArray from Avro logical map: {e}"),
            )
        })?;
        let map_field = with_optional_field_id(
            Field::new(
                arrow_field.name(),
                DataType::Map(entries_field, false),
                arrow_field.is_nullable(),
            ),
            field_id,
        );
        return Ok((map_field, Arc::new(map_arr)));
    }

    match arrow_field.data_type() {
        DataType::Struct(_) => {
            let sub_struct = array
                .as_struct_opt()
                .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Expected StructArray"))?;
            let hydrated =
                rehydrate_struct(sub_struct, avro_branch, has_field_ids, projected_schema)?;
            let f = with_optional_field_id(
                Field::new(
                    arrow_field.name(),
                    DataType::Struct(hydrated.fields().clone()),
                    arrow_field.is_nullable(),
                ),
                field_id,
            );
            Ok((f, Arc::new(hydrated)))
        }
        DataType::List(elem_field) => {
            let list = array
                .as_list_opt::<i32>()
                .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Expected ListArray"))?;
            let elem_id = avro_branch["element-id"].as_i64().map(|v| v as i32);
            let elem_target = elem_id
                .and_then(|id| projected_schema.and_then(|s| s.field_by_id(id)))
                .map(|f| f.field_type.as_ref());
            let (new_elem_field, new_vals) = rehydrate_field_and_array(
                elem_field,
                list.values(),
                non_null_avro_branch(&avro_branch["items"]),
                elem_id,
                has_field_ids,
                projected_schema,
                elem_target,
            )?;
            let elem_ref = Arc::new(new_elem_field);
            let new_list = ListArray::try_new(
                elem_ref.clone(),
                list.offsets().clone(),
                new_vals,
                list.nulls().cloned(),
            )
            .map_err(|e| {
                Error::new(
                    ErrorKind::DataInvalid,
                    format!("Failed to rebuild ListArray: {e}"),
                )
            })?;
            let f = with_optional_field_id(
                Field::new(
                    arrow_field.name(),
                    DataType::List(elem_ref),
                    arrow_field.is_nullable(),
                ),
                field_id,
            );
            Ok((f, Arc::new(new_list)))
        }
        DataType::Map(_entries_field, sorted) => {
            let map = array
                .as_map_opt()
                .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Expected MapArray"))?;
            let key_id = avro_branch["key-id"].as_i64().map(|v| v as i32);
            let val_id = avro_branch["value-id"].as_i64().map(|v| v as i32);
            let val_target = val_id
                .and_then(|id| projected_schema.and_then(|s| s.field_by_id(id)))
                .map(|f| f.field_type.as_ref());
            let entries = map.entries();
            let key_field = with_optional_field_id(entries.fields()[0].as_ref().clone(), key_id);
            let (val_field, val_col) = rehydrate_field_and_array(
                &entries.fields()[1],
                entries.column(1),
                non_null_avro_branch(&avro_branch["values"]),
                val_id,
                has_field_ids,
                projected_schema,
                val_target,
            )?;
            let kv_fields = Fields::from(vec![Arc::new(key_field), Arc::new(val_field)]);
            let kv_struct = StructArray::try_new_with_length(
                kv_fields.clone(),
                vec![entries.column(0).clone(), val_col],
                entries.nulls().cloned(),
                entries.len(),
            )
            .map_err(|e| {
                Error::new(
                    ErrorKind::DataInvalid,
                    format!("Failed to rebuild MapArray entries: {e}"),
                )
            })?;
            let new_entries_field = Arc::new(Field::new(
                DEFAULT_MAP_FIELD_NAME,
                DataType::Struct(kv_fields),
                false,
            ));
            let new_map = MapArray::try_new(
                new_entries_field.clone(),
                map.offsets().clone(),
                kv_struct,
                map.nulls().cloned(),
                *sorted,
            )
            .map_err(|e| {
                Error::new(
                    ErrorKind::DataInvalid,
                    format!("Failed to rebuild MapArray: {e}"),
                )
            })?;
            let f = with_optional_field_id(
                Field::new(
                    arrow_field.name(),
                    DataType::Map(new_entries_field, *sorted),
                    arrow_field.is_nullable(),
                ),
                field_id,
            );
            Ok((f, Arc::new(new_map)))
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            let want_utc = match target_iceberg_type {
                Some(Type::Primitive(PrimitiveType::Timestamp)) => false,
                Some(Type::Primitive(PrimitiveType::Timestamptz)) => true,
                _ => avro_branch
                    .get("adjust-to-utc")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(true),
            };
            let tz: Option<Arc<str>> = want_utc.then(|| "+00:00".into());
            let ts_arr = array
                .as_primitive::<TimestampMicrosecondType>()
                .clone()
                .with_timezone_opt(tz.clone());
            let f = with_optional_field_id(
                Field::new(
                    arrow_field.name(),
                    DataType::Timestamp(TimeUnit::Microsecond, tz),
                    arrow_field.is_nullable(),
                ),
                field_id,
            );
            Ok((f, Arc::new(ts_arr)))
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            let want_utc = match target_iceberg_type {
                Some(Type::Primitive(PrimitiveType::TimestampNs)) => false,
                Some(Type::Primitive(PrimitiveType::TimestamptzNs)) => true,
                _ => avro_branch
                    .get("adjust-to-utc")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(true),
            };
            let tz: Option<Arc<str>> = want_utc.then(|| "+00:00".into());
            let ts_arr = array
                .as_primitive::<TimestampNanosecondType>()
                .clone()
                .with_timezone_opt(tz.clone());
            let f = with_optional_field_id(
                Field::new(
                    arrow_field.name(),
                    DataType::Timestamp(TimeUnit::Nanosecond, tz),
                    arrow_field.is_nullable(),
                ),
                field_id,
            );
            Ok((f, Arc::new(ts_arr)))
        }
        _ => {
            let f = with_optional_field_id(arrow_field.clone(), field_id);
            Ok((f, array.clone()))
        }
    }
}

fn append_pos_column(batch: RecordBatch, start_pos: i64) -> Result<RecordBatch> {
    let num_rows = batch.num_rows();
    let pos_values: Vec<i64> = (start_pos..start_pos + num_rows as i64).collect();
    let pos_array: ArrayRef = Arc::new(Int64Array::from(pos_values));
    let pos_field = Arc::new(
        Field::new(RESERVED_COL_NAME_POS, DataType::Int64, false).with_metadata(HashMap::from([(
            FIELD_ID_META_KEY.to_string(),
            RESERVED_FIELD_ID_POS.to_string(),
        )])),
    );
    let mut fields = batch.schema_ref().fields().to_vec();
    fields.push(pos_field);
    let mut cols = batch.columns().to_vec();
    cols.push(pos_array);
    let options = RecordBatchOptions::new().with_row_count(Some(num_rows));
    RecordBatch::try_new_with_options(Arc::new(ArrowSchema::new(fields)), cols, &options).map_err(
        |e| {
            Error::new(
                ErrorKind::DataInvalid,
                format!("Failed to append _pos column to Avro batch: {e}"),
            )
        },
    )
}

fn read_zigzag_i64(bytes: &[u8], offset: &mut usize) -> Result<i64> {
    let mut shift = 0u32;
    let mut acc = 0u64;
    loop {
        if *offset >= bytes.len() {
            return Err(Error::new(
                ErrorKind::DataInvalid,
                "Unexpected EOF reading Avro varint",
            ));
        }
        let b = bytes[*offset];
        *offset += 1;
        acc |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            let signed = ((acc >> 1) as i64) ^ -((acc & 1) as i64);
            return Ok(signed);
        }
        shift += 7;
        if shift > 63 {
            return Err(Error::new(ErrorKind::DataInvalid, "Avro varint overflow"));
        }
    }
}

fn skip_len_prefixed_bytes(bytes: &[u8], offset: &mut usize) -> Result<()> {
    let len = read_zigzag_i64(bytes, offset)?;
    let len = usize::try_from(len).map_err(|_| {
        Error::new(
            ErrorKind::DataInvalid,
            format!("Negative Avro byte length {len}"),
        )
    })?;
    *offset = offset
        .checked_add(len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| {
            Error::new(
                ErrorKind::DataInvalid,
                "Avro metadata entry exceeds file length",
            )
        })?;
    Ok(())
}

/// Parses an OCF file's header end offset and slices the blocks whose preceding
/// 16-byte sync marker starts within `[start, start + length)`, returning the
/// reconstructed OCF bytes and the exact starting row offset of the slice.
fn slice_ocf_by_byte_range(bytes: &[u8], start: u64, length: u64) -> Result<(Bytes, i64)> {
    if bytes.len() < OCF_MAGIC.len() + 1 + OCF_SYNC_SIZE || &bytes[..4] != OCF_MAGIC {
        return Err(Error::new(
            ErrorKind::DataInvalid,
            "Invalid Avro OCF header magic",
        ));
    }
    let mut offset = 4usize;
    loop {
        let count = read_zigzag_i64(bytes, &mut offset)?;
        if count == 0 {
            break;
        }
        let entries = if count < 0 {
            let _byte_size = read_zigzag_i64(bytes, &mut offset)?;
            count
                .checked_neg()
                .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Invalid Avro map block count"))?
        } else {
            count
        };
        for _ in 0..entries {
            skip_len_prefixed_bytes(bytes, &mut offset)?;
            skip_len_prefixed_bytes(bytes, &mut offset)?;
        }
    }

    let header_sync_pos = offset;
    let header_end = offset
        .checked_add(OCF_SYNC_SIZE)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Truncated Avro OCF sync marker"))?;
    let sync_marker = &bytes[header_sync_pos..header_end];

    let end = start.saturating_add(length);
    let mut pos = header_end;
    let mut current_sync_pos = header_sync_pos as u64;
    let mut skipped_rows = 0i64;
    let mut slice_start: Option<usize> = None;
    let mut slice_end: usize = header_end;

    while pos < bytes.len() {
        let block_start = pos;
        let block_rows = read_zigzag_i64(bytes, &mut pos)?;
        let block_byte_size = read_zigzag_i64(bytes, &mut pos)?;
        let block_byte_size = usize::try_from(block_byte_size)
            .map_err(|_| Error::new(ErrorKind::DataInvalid, "Negative Avro block byte size"))?;
        let sync_start = pos
            .checked_add(block_byte_size)
            .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Avro block size overflow"))?;
        let block_end = sync_start
            .checked_add(OCF_SYNC_SIZE)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Truncated Avro OCF data block"))?;
        if &bytes[sync_start..block_end] != sync_marker {
            return Err(Error::new(
                ErrorKind::DataInvalid,
                "Invalid Avro OCF block sync marker",
            ));
        }

        if current_sync_pos < start {
            skipped_rows += block_rows;
        } else if current_sync_pos < end {
            if slice_start.is_none() {
                slice_start = Some(block_start);
            }
            slice_end = block_end;
        } else {
            break;
        }

        current_sync_pos = sync_start as u64;
        pos = block_end;
    }

    let mut out =
        Vec::with_capacity(header_end + slice_start.map_or(0, |s| slice_end.saturating_sub(s)));
    out.extend_from_slice(&bytes[..header_end]);
    if let Some(s) = slice_start {
        out.extend_from_slice(&bytes[s..slice_end]);
    }
    Ok((Bytes::from(out), skipped_rows))
}

#[derive(Debug, Default)]
struct IcebergAvroOcfFormat {
    sync_marker: [u8; OCF_SYNC_SIZE],
}

fn write_avro_long<W: Write>(writer: &mut W, value: i64) -> std::result::Result<(), AvroError> {
    let mut zz = ((value << 1) ^ (value >> 63)) as u64;
    let mut buf = [0u8; 10];
    let mut i = 0;
    while (zz & !0x7F) != 0 {
        buf[i] = ((zz & 0x7F) as u8) | 0x80;
        i += 1;
        zz >>= 7;
    }
    buf[i] = (zz & 0x7F) as u8;
    writer.write_all(&buf[..=i])?;
    Ok(())
}

fn write_avro_bytes<W: Write>(writer: &mut W, bytes: &[u8]) -> std::result::Result<(), AvroError> {
    write_avro_long(writer, bytes.len() as i64)?;
    writer.write_all(bytes)?;
    Ok(())
}

impl AvroFormat for IcebergAvroOcfFormat {
    const NEEDS_PREFIX: bool = false;

    fn start_stream<W: Write>(
        &mut self,
        writer: &mut W,
        schema: &ArrowSchema,
        compression: Option<AvroCompressionCodec>,
    ) -> std::result::Result<(), AvroError> {
        rand::rng().fill_bytes(&mut self.sync_marker);
        let avro_schema_json = schema.metadata().get(SCHEMA_METADATA_KEY).ok_or_else(|| {
            AvroError::SchemaError("Missing avro.schema in IcebergAvroOcfFormat".to_string())
        })?;
        let codec_str = match compression {
            Some(AvroCompressionCodec::Deflate) => "deflate",
            Some(AvroCompressionCodec::Snappy) => "snappy",
            Some(AvroCompressionCodec::ZStandard) => "zstandard",
            Some(AvroCompressionCodec::Bzip2) => "bzip2",
            Some(AvroCompressionCodec::Xz) => "xz",
            None => "null",
        };
        let mut extra_meta = BTreeMap::new();
        for (k, v) in schema.metadata() {
            if let Some(meta_key) = k.strip_prefix(OCF_META_PREFIX) {
                extra_meta.insert(meta_key, v.as_bytes());
            }
        }

        writer.write_all(OCF_MAGIC)?;
        write_avro_long(writer, 2 + extra_meta.len() as i64)?;
        write_avro_bytes(writer, SCHEMA_METADATA_KEY.as_bytes())?;
        write_avro_bytes(writer, avro_schema_json.as_bytes())?;
        write_avro_bytes(writer, CODEC_METADATA_KEY.as_bytes())?;
        write_avro_bytes(writer, codec_str.as_bytes())?;
        for (k, v) in extra_meta {
            write_avro_bytes(writer, k.as_bytes())?;
            write_avro_bytes(writer, v)?;
        }
        write_avro_long(writer, 0)?;
        writer.write_all(&self.sync_marker)?;
        Ok(())
    }

    fn sync_marker(&self) -> Option<&[u8; OCF_SYNC_SIZE]> {
        Some(&self.sync_marker)
    }
}

struct AvroWriteBuilder {
    output_file: OutputFile,
    schema: Option<SchemaRef>,
    engine_schema: Option<ArrowSchemaRef>,
    content: DataContentType,
    properties: HashMap<String, String>,
    metadata: BTreeMap<String, String>,
    overwrite: bool,
    key_metadata: Option<StandardKeyMetadata>,
    encryption_key: Option<SecureKey>,
    aad_prefix: Option<Box<[u8]>>,
}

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

fn annotate_avro_timestamps(avro_val: &mut JsonValue, iceberg_type: &Type) {
    match avro_val {
        JsonValue::Array(branches) => {
            for branch in branches {
                if branch.as_str() != Some("null") {
                    annotate_avro_timestamps(branch, iceberg_type);
                }
            }
        }
        JsonValue::Object(obj) => match iceberg_type {
            Type::Struct(s) => {
                if let Some(JsonValue::Array(fields)) = obj.get_mut("fields") {
                    for (avro_field, ic_field) in fields.iter_mut().zip(s.fields()) {
                        if let Some(t) = avro_field.get_mut("type") {
                            annotate_avro_timestamps(t, &ic_field.field_type);
                        }
                    }
                }
            }
            Type::List(list) => {
                if let Some(items) = obj.get_mut("items") {
                    annotate_avro_timestamps(items, &list.element_field.field_type);
                }
            }
            Type::Map(map) => {
                if obj.get("type").and_then(JsonValue::as_str) == Some("map") {
                    if let Some(values) = obj.get_mut("values") {
                        annotate_avro_timestamps(values, &map.value_field.field_type);
                    }
                } else if let Some(JsonValue::Object(item_obj)) = obj.get_mut("items")
                    && let Some(JsonValue::Array(kv_fields)) = item_obj.get_mut("fields")
                    && kv_fields.len() == 2
                {
                    if let Some(kt) = kv_fields[0].get_mut("type") {
                        annotate_avro_timestamps(kt, &map.key_field.field_type);
                    }
                    if let Some(vt) = kv_fields[1].get_mut("type") {
                        annotate_avro_timestamps(vt, &map.value_field.field_type);
                    }
                }
            }
            Type::Primitive(PrimitiveType::Timestamp | PrimitiveType::TimestampNs) => {
                obj.insert("adjust-to-utc".to_string(), JsonValue::Bool(false));
            }
            Type::Primitive(PrimitiveType::Timestamptz | PrimitiveType::TimestamptzNs) => {
                obj.insert("adjust-to-utc".to_string(), JsonValue::Bool(true));
            }
            _ => {}
        },
        _ => {}
    }
}

fn rewrite_field_for_avro_writer(field: &Field) -> Field {
    match field.data_type() {
        DataType::Struct(children) => {
            let new_children: Vec<FieldRef> = children
                .iter()
                .map(|c| Arc::new(rewrite_field_for_avro_writer(c)))
                .collect();
            field
                .clone()
                .with_data_type(DataType::Struct(new_children.into()))
        }
        DataType::List(elem) => {
            let new_elem = Arc::new(rewrite_field_for_avro_writer(elem));
            field.clone().with_data_type(DataType::List(new_elem))
        }
        DataType::Map(entries, sorted) => {
            let DataType::Struct(kv_fields) = entries.data_type() else {
                return field.clone();
            };
            let new_key = Arc::new(rewrite_field_for_avro_writer(&kv_fields[0]));
            let new_val = Arc::new(rewrite_field_for_avro_writer(&kv_fields[1]));
            let new_kv = DataType::Struct(Fields::from(vec![new_key.clone(), new_val]));
            if matches!(
                new_key.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            ) {
                let new_entries = Arc::new(Field::new(entries.name(), new_kv, false));
                field
                    .clone()
                    .with_data_type(DataType::Map(new_entries, *sorted))
            } else {
                let item_field = Arc::new(Field::new("item", new_kv, false));
                field.clone().with_data_type(DataType::List(item_field))
            }
        }
        _ => field.clone(),
    }
}

fn rewrite_array_for_avro_writer(array: &ArrayRef, target_field: &Field) -> Result<ArrayRef> {
    if array.data_type() == target_field.data_type() {
        return Ok(array.clone());
    }
    match (array.data_type(), target_field.data_type()) {
        (DataType::Struct(_), DataType::Struct(tgt_fields)) => {
            let s = array
                .as_struct_opt()
                .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Expected StructArray"))?;
            let cols = s
                .columns()
                .iter()
                .zip(tgt_fields.iter())
                .map(|(c, f)| rewrite_array_for_avro_writer(c, f))
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(
                StructArray::try_new_with_length(
                    tgt_fields.clone(),
                    cols,
                    s.nulls().cloned(),
                    s.len(),
                )
                .map_err(|e| {
                    Error::new(
                        ErrorKind::DataInvalid,
                        format!("Failed to convert struct for Avro writer: {e}"),
                    )
                })?,
            ))
        }
        (DataType::List(_), DataType::List(tgt_elem)) => {
            let l = array
                .as_list_opt::<i32>()
                .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Expected ListArray"))?;
            let vals = rewrite_array_for_avro_writer(l.values(), tgt_elem)?;
            Ok(Arc::new(
                ListArray::try_new(
                    tgt_elem.clone(),
                    l.offsets().clone(),
                    vals,
                    l.nulls().cloned(),
                )
                .map_err(|e| {
                    Error::new(
                        ErrorKind::DataInvalid,
                        format!("Failed to convert list for Avro writer: {e}"),
                    )
                })?,
            ))
        }
        (DataType::Map(_, _), DataType::List(tgt_item)) => {
            let m = array
                .as_map_opt()
                .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Expected MapArray"))?;
            let DataType::Struct(tgt_kv_fields) = tgt_item.data_type() else {
                return Err(Error::new(
                    ErrorKind::DataInvalid,
                    "Expected struct item for logical map array",
                ));
            };
            let entries = m.entries();
            let k_col = rewrite_array_for_avro_writer(entries.column(0), &tgt_kv_fields[0])?;
            let v_col = rewrite_array_for_avro_writer(entries.column(1), &tgt_kv_fields[1])?;
            let kv_struct = StructArray::try_new_with_length(
                tgt_kv_fields.clone(),
                vec![k_col, v_col],
                entries.nulls().cloned(),
                entries.len(),
            )
            .map_err(|e| {
                Error::new(
                    ErrorKind::DataInvalid,
                    format!("Failed to convert map entries for Avro writer: {e}"),
                )
            })?;
            Ok(Arc::new(
                ListArray::try_new(
                    tgt_item.clone(),
                    m.offsets().clone(),
                    Arc::new(kv_struct),
                    m.nulls().cloned(),
                )
                .map_err(|e| {
                    Error::new(
                        ErrorKind::DataInvalid,
                        format!("Failed to convert map to list for Avro writer: {e}"),
                    )
                })?,
            ))
        }
        (DataType::Map(_, _), DataType::Map(tgt_entries, sorted)) => {
            let m = array
                .as_map_opt()
                .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Expected MapArray"))?;
            let DataType::Struct(tgt_kv_fields) = tgt_entries.data_type() else {
                return Err(Error::new(
                    ErrorKind::DataInvalid,
                    "Expected struct entries in Map",
                ));
            };
            let entries = m.entries();
            let k_col = rewrite_array_for_avro_writer(entries.column(0), &tgt_kv_fields[0])?;
            let v_col = rewrite_array_for_avro_writer(entries.column(1), &tgt_kv_fields[1])?;
            let kv_struct = StructArray::try_new_with_length(
                tgt_kv_fields.clone(),
                vec![k_col, v_col],
                entries.nulls().cloned(),
                entries.len(),
            )
            .map_err(|e| {
                Error::new(
                    ErrorKind::DataInvalid,
                    format!("Failed to convert map entries for Avro writer: {e}"),
                )
            })?;
            Ok(Arc::new(
                MapArray::try_new(
                    tgt_entries.clone(),
                    m.offsets().clone(),
                    kv_struct,
                    m.nulls().cloned(),
                    *sorted,
                )
                .map_err(|e| {
                    Error::new(
                        ErrorKind::DataInvalid,
                        format!("Failed to convert map for Avro writer: {e}"),
                    )
                })?,
            ))
        }
        _ => Ok(array.clone()),
    }
}

#[async_trait::async_trait]
impl FormatWriteBuilder for AvroWriteBuilder {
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

    async fn build(mut self: Box<Self>) -> Result<Box<dyn FileAppender<Data = RecordBatch>>> {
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
                    "Schema must be set before building Avro writer",
                ));
            }
        };

        ensure_output_writable(&self.output_file, self.overwrite).await?;
        let key_metadata = resolve_encryption_key_metadata(
            self.key_metadata,
            self.encryption_key,
            self.aad_prefix,
        )?;
        let codec = parse_avro_compression(&self.properties, self.content)?;

        let avro_schema = schema_to_avro_schema("table", &schema)?;
        let mut avro_schema_val = serde_json::to_value(&avro_schema)?;
        annotate_avro_timestamps(
            &mut avro_schema_val,
            &Type::Struct(schema.as_struct().clone()),
        );
        let avro_schema_json = serde_json::to_string(&avro_schema_val)?;

        self.metadata
            .entry("iceberg.schema".to_string())
            .or_insert(serde_json::to_string(schema.as_ref())?);

        let target_arrow_schema = Arc::new(schema_to_arrow_schema(&schema)?);
        let writer_fields: Vec<FieldRef> = target_arrow_schema
            .fields()
            .iter()
            .map(|f| Arc::new(rewrite_field_for_avro_writer(f)))
            .collect();
        let mut schema_meta = HashMap::with_capacity(1 + self.metadata.len());
        schema_meta.insert(SCHEMA_METADATA_KEY.to_string(), avro_schema_json);
        for (k, v) in &self.metadata {
            schema_meta.insert(format!("{OCF_META_PREFIX}{k}"), v.clone());
        }
        let writer_arrow_schema =
            Arc::new(ArrowSchema::new_with_metadata(writer_fields, schema_meta));

        let writer = AvroWriterBuilder::new(writer_arrow_schema.as_ref().clone())
            .with_compression(codec)
            .build::<Vec<u8>, IcebergAvroOcfFormat>(Vec::new())
            .map_err(|e| {
                Error::new(
                    ErrorKind::Unexpected,
                    "Failed to initialize Avro OCF writer",
                )
                .with_source(e)
            })?;

        Ok(Box::new(AvroFileAppender {
            output_file: self.output_file,
            target_arrow_schema,
            writer_arrow_schema,
            engine_schema: self.engine_schema,
            content: self.content,
            writer,
            current_row_num: 0,
            approx_payload_bytes: 0,
            key_metadata,
            min_delete_path: None,
            max_delete_path: None,
        }))
    }
}

struct AvroFileAppender {
    output_file: OutputFile,
    target_arrow_schema: ArrowSchemaRef,
    writer_arrow_schema: ArrowSchemaRef,
    engine_schema: Option<ArrowSchemaRef>,
    content: DataContentType,
    writer: ArrowAvroWriter<Vec<u8>, IcebergAvroOcfFormat>,
    current_row_num: usize,
    approx_payload_bytes: usize,
    key_metadata: Option<StandardKeyMetadata>,
    min_delete_path: Option<String>,
    max_delete_path: Option<String>,
}

impl AvroFileAppender {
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

#[async_trait::async_trait]
impl FileAppender for AvroFileAppender {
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

        self.current_row_num += avro_batch.num_rows();
        self.approx_payload_bytes += avro_batch.get_array_memory_size();
        self.writer.write(&avro_batch).map_err(|e| {
            Error::new(ErrorKind::Unexpected, "Failed to write Avro batch").with_source(e)
        })
    }

    fn current_row_num(&self) -> usize {
        self.current_row_num
    }

    fn current_written_size(&self) -> usize {
        self.approx_payload_bytes
    }

    async fn close(mut self: Box<Self>) -> Result<DataFileBuilder> {
        self.writer.finish().map_err(|e| {
            Error::new(ErrorKind::Unexpected, "Failed to finish Avro OCF writer").with_source(e)
        })?;
        let plaintext = Bytes::from(self.writer.into_inner());
        let location = self.output_file.location().to_string();

        let (stored_size, encoded_key_metadata) = match self.key_metadata {
            Some(km) => {
                let encrypted_out = EncryptedOutputFile::new(self.output_file, km);
                let file_meta = encrypted_out.write(plaintext).await?;
                let updated_km = encrypted_out.key_metadata_with_saved_file_metadata(&file_meta);
                (file_meta.size, Some(updated_km.encode()?.into_vec()))
            }
            None => {
                let size = plaintext.len() as u64;
                self.output_file.write(plaintext).await?;
                (size, None)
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

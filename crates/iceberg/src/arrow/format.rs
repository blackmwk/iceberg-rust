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
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, ListArray, MapArray, RecordBatch, RecordBatchOptions, StructArray,
};
use arrow_cast::{CastOptions, cast_with_options};
use arrow_schema::{DataType, Field, Fields, SchemaRef as ArrowSchemaRef};
use futures::{Stream, StreamExt};
pub use parquet::arrow::PARQUET_FIELD_ID_META_KEY as FIELD_ID_META_KEY;

use crate::Result;
use crate::arrow::record_batch_transformer::{RecordBatchTransformerBuilder, StructConstant};
use crate::arrow::{RecordBatchTransformer, schema_to_arrow_schema};
use crate::error::invalid_data;
use crate::formats::dynamic::DynFormatModelRef;
use crate::formats::{BoxBatchStream, FileReader, FormatModelRegistry};
use crate::metadata_columns::{
    RESERVED_FIELD_ID_PARTITION, RESERVED_FIELD_ID_POS, get_metadata_field,
};
use crate::spec::{DataFileFormat, Datum, Literal, NameMapping, Schema, SchemaRef, Type};

pub(crate) type ArrowFormatModelRef = DynFormatModelRef<RecordBatch, ArrowSchemaRef>;

pub(crate) fn scan_format_model(
    registry: &FormatModelRegistry,
    format: DataFileFormat,
) -> Result<Option<ArrowFormatModelRef>> {
    if format == DataFileFormat::Parquet {
        registry.get_model(format)
    } else {
        registry.model(format).map(Some)
    }
}

/// A file reader that projects decoded Arrow batches to the requested output schema.
pub struct ArrowBatchReader {
    schema: ArrowSchemaRef,
    stream: BoxBatchStream<RecordBatch>,
}

impl ArrowBatchReader {
    /// Applies the Iceberg projection followed by any engine-specific type conversions.
    ///
    /// `source_schema` must match the decoded batches in `stream`, including virtual columns.
    pub fn try_new(
        source_schema: ArrowSchemaRef,
        stream: impl Stream<Item = Result<RecordBatch>> + Send + 'static,
        mut transformer: Option<RecordBatchTransformer>,
        engine_projection: Option<ArrowSchemaRef>,
    ) -> Result<Self> {
        let schema = match &mut transformer {
            Some(transformer) => transformer.prepare(&source_schema)?,
            None => source_schema,
        };
        let schema = engine_projection.clone().unwrap_or(schema);
        let stream = stream.map(move |batch| {
            let batch = match &mut transformer {
                Some(transformer) => transformer.process_record_batch(batch?)?,
                None => batch?,
            };
            match &engine_projection {
                Some(projection) => cast_batch_to_engine_projection(batch, projection),
                None => Ok(batch),
            }
        });
        Ok(Self {
            schema,
            stream: stream.boxed(),
        })
    }
}

impl Stream for ArrowBatchReader {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.stream.as_mut().poll_next(cx)
    }
}

impl FileReader for ArrowBatchReader {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;

    fn schema(&self) -> &Self::Schema {
        &self.schema
    }
}

fn field_id_opt(field: &Field) -> Option<i32> {
    field
        .metadata()
        .get(FIELD_ID_META_KEY)
        .and_then(|v| v.parse::<i32>().ok())
}

/// Aligns input columns to the Iceberg writer schema by field ID, name, or position.
pub fn coerce_batch_to_arrow_schema<'a>(
    batch: &'a RecordBatch,
    target_schema: &ArrowSchemaRef,
    engine_schema: Option<&ArrowSchemaRef>,
) -> Result<Cow<'a, RecordBatch>> {
    if let Some(engine_schema) = engine_schema
        && batch.num_columns() != engine_schema.fields().len()
    {
        return Err(invalid_data!(
            "Input batch column count {} does not match engine schema column count {}",
            batch.num_columns(),
            engine_schema.fields().len()
        ));
    }

    if batch.schema() == *target_schema {
        return Ok(Cow::Borrowed(batch));
    }

    let columns = coerce_struct_columns(
        batch.columns(),
        batch.schema_ref().fields(),
        target_schema.fields(),
        batch.num_rows(),
    )?;
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    let coerced = RecordBatch::try_new_with_options(target_schema.clone(), columns, &options)
        .map_err(|e| invalid_data!("Failed to align batch to target schema: {e}"))?;
    Ok(Cow::Owned(coerced))
}

fn coerce_struct_columns(
    source_columns: &[ArrayRef],
    source_fields: &Fields,
    target_fields: &Fields,
    num_rows: usize,
) -> Result<Vec<ArrayRef>> {
    let mut cols = Vec::with_capacity(target_fields.len());
    let same_arity = source_fields.len() == target_fields.len();

    for (target_idx, target_field) in target_fields.iter().enumerate() {
        let source_idx = if let Some(target_id) = field_id_opt(target_field) {
            source_fields
                .iter()
                .position(|sf| field_id_opt(sf) == Some(target_id))
                .or_else(|| {
                    source_fields
                        .iter()
                        .position(|sf| sf.name() == target_field.name())
                })
                .or_else(|| same_arity.then_some(target_idx))
        } else {
            source_fields
                .iter()
                .position(|sf| sf.name() == target_field.name())
                .or_else(|| same_arity.then_some(target_idx))
        };

        let Some(src_idx) = source_idx else {
            if target_field.is_nullable() {
                cols.push(arrow_array::new_null_array(
                    target_field.data_type(),
                    num_rows,
                ));
                continue;
            }
            return Err(invalid_data!(
                "Missing required field `{}` in input batch",
                target_field.name()
            ));
        };

        let coerced = coerce_array(&source_columns[src_idx], target_field)?;
        if !target_field.is_nullable() && coerced.null_count() > 0 {
            return Err(invalid_data!(
                "Required field `{}` contains {} null values",
                target_field.name(),
                coerced.null_count()
            ));
        }
        cols.push(coerced);
    }

    Ok(cols)
}

fn coerce_array(source: &ArrayRef, target_field: &Field) -> Result<ArrayRef> {
    if source.data_type() == target_field.data_type() {
        return Ok(source.clone());
    }

    match (source.data_type(), target_field.data_type()) {
        (DataType::Struct(src_fields), DataType::Struct(tgt_fields)) => {
            let src_struct = source.as_struct_opt().ok_or_else(|| {
                invalid_data!("Expected StructArray for `{}`", target_field.name())
            })?;
            let child_cols = coerce_struct_columns(
                src_struct.columns(),
                src_fields,
                tgt_fields,
                src_struct.len(),
            )?;
            Ok(Arc::new(
                StructArray::try_new_with_length(
                    tgt_fields.clone(),
                    child_cols,
                    src_struct.nulls().cloned(),
                    src_struct.len(),
                )
                .map_err(|e| {
                    invalid_data!("Failed to coerce struct `{}`: {e}", target_field.name())
                })?,
            ))
        }
        (DataType::List(_), DataType::List(tgt_elem)) => {
            let src_list = source
                .as_list_opt::<i32>()
                .ok_or_else(|| invalid_data!("Expected ListArray for `{}`", target_field.name()))?;
            let elems = coerce_array(src_list.values(), tgt_elem)?;
            Ok(Arc::new(
                ListArray::try_new(
                    tgt_elem.clone(),
                    src_list.offsets().clone(),
                    elems,
                    src_list.nulls().cloned(),
                )
                .map_err(|e| {
                    invalid_data!("Failed to coerce list `{}`: {e}", target_field.name())
                })?,
            ))
        }
        (DataType::Map(_, _), DataType::Map(tgt_entries, sorted)) => {
            let src_map = source
                .as_map_opt()
                .ok_or_else(|| invalid_data!("Expected MapArray for `{}`", target_field.name()))?;
            let DataType::Struct(tgt_kv_fields) = tgt_entries.data_type() else {
                return Err(invalid_data!(
                    "Expected struct entries in target Map type for `{}`",
                    target_field.name()
                ));
            };
            let src_entries = src_map.entries();
            let kv_cols = coerce_struct_columns(
                src_entries.columns(),
                src_entries.fields(),
                tgt_kv_fields,
                src_entries.len(),
            )?;
            let entries_struct = StructArray::try_new_with_length(
                tgt_kv_fields.clone(),
                kv_cols,
                src_entries.nulls().cloned(),
                src_entries.len(),
            )
            .map_err(|e| {
                invalid_data!(
                    "Failed to coerce map entries `{}`: {e}",
                    target_field.name()
                )
            })?;
            Ok(Arc::new(
                MapArray::try_new(
                    tgt_entries.clone(),
                    src_map.offsets().clone(),
                    entries_struct,
                    src_map.nulls().cloned(),
                    *sorted,
                )
                .map_err(|e| {
                    invalid_data!("Failed to coerce map `{}`: {e}", target_field.name())
                })?,
            ))
        }
        (_, target_dt) => cast_with_options(source, target_dt, &CastOptions {
            safe: false,
            ..Default::default()
        })
        .map_err(|e| {
            invalid_data!(
                "Failed to cast column `{}` from {} to {target_dt}: {e}",
                target_field.name(),
                source.data_type()
            )
        }),
    }
}

/// Casts a decoded batch to the requested engine projection.
pub fn cast_batch_to_engine_projection(
    batch: RecordBatch,
    engine_projection: &ArrowSchemaRef,
) -> Result<RecordBatch> {
    if batch.schema() == *engine_projection {
        return Ok(batch);
    }
    let cols = coerce_struct_columns(
        batch.columns(),
        batch.schema_ref().fields(),
        engine_projection.fields(),
        batch.num_rows(),
    )?;
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    RecordBatch::try_new_with_options(engine_projection.clone(), cols, &options)
        .map_err(|e| invalid_data!("Failed to cast batch to engine projection: {e}"))
}

/// Assigns IDs to a file schema using its name mapping or the Iceberg positional fallback.
pub fn assign_field_ids(
    schema: ArrowSchemaRef,
    mapping: Option<&NameMapping>,
) -> Result<ArrowSchemaRef> {
    match mapping {
        Some(mapping) => crate::arrow::reader::apply_name_mapping_to_arrow_schema(schema, mapping),
        None => Ok(crate::arrow::reader::add_fallback_field_ids_to_arrow_schema(&schema)),
    }
}

impl RecordBatchTransformer {
    /// Projects decoded batches to an Iceberg schema with per-file field constants.
    pub fn for_projection(schema: SchemaRef, constants: &HashMap<i32, Literal>) -> Result<Self> {
        let field_ids: Vec<_> = schema
            .as_struct()
            .fields()
            .iter()
            .map(|field| field.id)
            .collect();
        let mut builder = RecordBatchTransformerBuilder::new(schema.clone(), &field_ids);
        builder = apply_id_to_constant(builder, &schema, constants)?;
        if field_ids.contains(&RESERVED_FIELD_ID_POS) {
            builder = builder.with_virtual_field(RESERVED_FIELD_ID_POS);
        }
        Ok(builder.build())
    }
}

fn apply_id_to_constant(
    mut builder: RecordBatchTransformerBuilder,
    projected_schema: &Schema,
    constants: &HashMap<i32, Literal>,
) -> Result<RecordBatchTransformerBuilder> {
    for (&field_id, literal) in constants {
        if field_id == RESERVED_FIELD_ID_PARTITION
            && let Literal::Struct(struct_val) = literal
        {
            let Some(field) = projected_schema.field_by_id(field_id) else {
                continue;
            };
            let Type::Struct(struct_type) = field.field_type.as_ref() else {
                return Err(invalid_data!(
                    "_partition field must have struct type, got {}",
                    field.field_type
                ));
            };
            let arrow_struct = schema_to_arrow_schema(
                &Schema::builder()
                    .with_fields(struct_type.fields().to_vec())
                    .build()?,
            )?;
            let mut child_vals = Vec::with_capacity(struct_type.fields().len());
            for item in struct_val.iter() {
                match item {
                    None => child_vals.push(None),
                    Some(Literal::Primitive(p)) => child_vals.push(Some(p.clone())),
                    Some(other) => {
                        return Err(invalid_data!(
                            "Non-primitive child constant in _partition: {other:?}"
                        ));
                    }
                }
            }
            let sc = StructConstant::new(arrow_struct.fields().clone(), child_vals)?;
            builder = builder.with_partition_constant(sc);
            continue;
        }

        let field_type = if let Some(f) = projected_schema.field_by_id(field_id) {
            f.field_type.clone()
        } else if let Ok(meta_field) = get_metadata_field(field_id) {
            meta_field.field_type.clone()
        } else {
            continue;
        };

        let (Type::Primitive(prim_type), Literal::Primitive(prim_lit)) =
            (field_type.as_ref(), literal)
        else {
            return Err(invalid_data!(
                "Constant for field id {field_id} must be a primitive matching {field_type}"
            ));
        };
        builder = builder.with_constant(field_id, Datum::new(prim_type.clone(), prim_lit.clone()));
    }
    Ok(builder)
}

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

use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, ListArray, MapArray, RecordBatch, RecordBatchOptions, StructArray,
};
use arrow_cast::{CastOptions, cast_with_options};
use arrow_schema::{DataType, Field, Fields, SchemaRef as ArrowSchemaRef};
use parquet::arrow::PARQUET_FIELD_ID_META_KEY;

use crate::arrow::record_batch_transformer::{RecordBatchTransformerBuilder, StructConstant};
use crate::arrow::schema_to_arrow_schema;
use crate::encryption::{SecureKey, StandardKeyMetadata};
use crate::error::invalid_data;
use crate::io::OutputFile;
use crate::metadata_columns::{RESERVED_FIELD_ID_PARTITION, get_metadata_field};
use crate::spec::{Datum, Literal, Schema, Type};
use crate::{Error, ErrorKind, Result};

pub(super) fn resolve_encryption_key_metadata(
    key_metadata: Option<StandardKeyMetadata>,
    encryption_key: Option<SecureKey>,
    aad_prefix: Option<Box<[u8]>>,
) -> Result<Option<StandardKeyMetadata>> {
    match (key_metadata, encryption_key, aad_prefix) {
        (None, None, None) => Ok(None),
        (None, None, Some(_)) => Err(invalid_data!(
            "AAD prefix cannot be set without a file encryption key or key metadata"
        )),
        (Some(km), None, None) => Ok(Some(km)),
        (Some(km), None, Some(aad)) => Ok(Some(km.with_aad_prefix(&aad))),
        (existing, Some(key), aad) => {
            let mut km = StandardKeyMetadata::from(key);
            if let Some(aad) = aad {
                km = km.with_aad_prefix(&aad);
            } else if let Some(prev) = existing.as_ref().and_then(|m| m.aad_prefix()) {
                km = km.with_aad_prefix(prev);
            }
            Ok(Some(km))
        }
    }
}

pub(super) async fn ensure_output_writable(
    output_file: &OutputFile,
    overwrite: bool,
) -> Result<()> {
    if !overwrite && output_file.exists().await? {
        return Err(Error::new(
            ErrorKind::PreconditionFailed,
            format!(
                "Already exists, cannot overwrite: {}",
                output_file.location()
            ),
        ));
    }
    Ok(())
}

fn field_id_opt(field: &Field) -> Option<i32> {
    field
        .metadata()
        .get(PARQUET_FIELD_ID_META_KEY)
        .and_then(|v| v.parse::<i32>().ok())
}

pub(super) fn coerce_batch_to_arrow_schema<'a>(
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

pub(super) fn cast_batch_to_engine_projection(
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

pub(super) fn apply_id_to_constant(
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

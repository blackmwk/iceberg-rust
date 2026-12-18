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

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{TimestampMicrosecondType, TimestampNanosecondType};
use arrow_array::{
    Array, ArrayRef, ListArray, MapArray, RecordBatch, RecordBatchOptions, StructArray,
};
use arrow_schema::{
    DataType, Field, Fields, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef, TimeUnit,
};
use iceberg::arrow::{DEFAULT_MAP_FIELD_NAME, FIELD_ID_META_KEY, assign_field_ids};
use iceberg::spec::{NameMapping, PrimitiveType, Schema, Type};
use iceberg::{Error, ErrorKind, Result};
use serde_json::Value as JsonValue;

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

pub(super) fn avro_json_has_field_ids(avro_schema: &JsonValue) -> bool {
    avro_schema["fields"]
        .as_array()
        .and_then(|fields| fields.first())
        .is_some_and(|f| f.get("field-id").and_then(JsonValue::as_i64).is_some())
}

pub(super) fn rehydrate_avro_batch(
    batch: RecordBatch,
    avro_schema: &JsonValue,
    has_field_ids: bool,
    name_mapping: Option<&NameMapping>,
    projected_schema: Option<&Schema>,
) -> Result<RecordBatch> {
    let num_rows = batch.num_rows();
    let struct_arr = StructArray::from(batch);
    let hydrated_struct =
        rehydrate_struct(&struct_arr, avro_schema, has_field_ids, projected_schema)?;

    let mut schema: ArrowSchemaRef = Arc::new(ArrowSchema::new(hydrated_struct.fields().clone()));
    if !has_field_ids {
        schema = assign_field_ids(schema, name_mapping)?;
    }

    let options = RecordBatchOptions::new().with_row_count(Some(num_rows));
    RecordBatch::try_new_with_options(schema, hydrated_struct.columns().to_vec(), &options).map_err(
        |e| {
            Error::new(
                ErrorKind::DataInvalid,
                format!("Failed to construct Avro RecordBatch: {e}"),
            )
        },
    )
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

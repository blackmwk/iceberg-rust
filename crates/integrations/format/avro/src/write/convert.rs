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
use arrow_array::{Array, ArrayRef, ListArray, MapArray, StructArray};
use arrow_schema::{DataType, Field, FieldRef, Fields};
use iceberg::spec::{PrimitiveType, Type};
use iceberg::{Error, ErrorKind, Result};
use serde_json::Value as JsonValue;

pub(super) fn annotate_avro_timestamps(avro_val: &mut JsonValue, iceberg_type: &Type) {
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

pub(super) fn rewrite_field_for_avro_writer(field: &Field) -> Field {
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

pub(super) fn rewrite_array_for_avro_writer(
    array: &ArrayRef,
    target_field: &Field,
) -> Result<ArrayRef> {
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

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

mod rehydrate;

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, Int64Array, RecordBatch, RecordBatchOptions};
use arrow_avro::reader::ReaderBuilder as AvroReaderBuilder;
use arrow_avro::schema::SCHEMA_METADATA_KEY;
use arrow_schema::{DataType, Field, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef};
use arrow_select::filter::filter_record_batch;
use futures::StreamExt;
use iceberg::arrow::{ArrowBatchReader, FIELD_ID_META_KEY, RecordBatchTransformer};
use iceberg::encryption::{EncryptedInputFile, StandardKeyMetadata};
use iceberg::formats::{FileReader, FileReaderBuilder, ReaderBuilderContext};
use iceberg::metadata_columns::{RESERVED_COL_NAME_POS, RESERVED_FIELD_ID_POS};
use iceberg::{Error, ErrorKind, Result};
use serde_json::Value as JsonValue;

use self::rehydrate::{avro_json_has_field_ids, rehydrate_avro_batch};
use crate::ocf::slice_ocf_by_byte_range;

/// Opens Avro files as Arrow record batch streams.
pub struct AvroReadBuilder;

impl FileReaderBuilder for AvroReadBuilder {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;
    type Reader = ArrowBatchReader;

    async fn build(&self, context: ReaderBuilderContext<Self::Schema>) -> Result<Self::Reader> {
        let ReaderBuilderContext {
            input_file,
            projected_schema,
            engine_projection,
            name_mapping,
            split,
            batch_size,
            id_to_constant,
            key_metadata,
            position_deletes,
            equality_deletes,
            ..
        } = context;
        let key_metadata = key_metadata
            .map(|metadata| StandardKeyMetadata::decode(metadata.as_bytes()))
            .transpose()?;
        let project_pos = projected_schema
            .as_ref()
            .is_some_and(|schema| schema.field_by_id(RESERVED_FIELD_ID_POS).is_some());
        let transformer = projected_schema
            .as_ref()
            .map(|schema| RecordBatchTransformer::for_projection(schema.clone(), &id_to_constant))
            .transpose()?;
        let raw_bytes = match key_metadata {
            Some(km) => EncryptedInputFile::new(input_file, km).read().await?,
            None => input_file.read().await?,
        };

        let (ocf_bytes, mut current_row_pos) = match split {
            Some(range) => slice_ocf_by_byte_range(&raw_bytes, range)?,
            None => (raw_bytes, 0i64),
        };

        let mut reader_builder = AvroReaderBuilder::new();
        if let Some(bs) = batch_size {
            reader_builder = reader_builder.with_batch_size(bs);
        }
        let reader = reader_builder.build(Cursor::new(ocf_bytes)).map_err(|e| {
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

        let delete_projection = projected_schema.clone();
        let hydrate = move |batch, start_pos| {
            let batch = rehydrate_avro_batch(
                batch,
                &avro_schema,
                has_field_ids,
                name_mapping.as_deref(),
                projected_schema.as_deref(),
            )?;
            if project_pos {
                append_pos_column(batch, start_pos)
            } else {
                Ok(batch)
            }
        };
        // Apply the same field IDs and logical types even when no data blocks are read.
        let source_schema = hydrate(RecordBatch::new_empty(reader.schema()), 0)?.schema();
        let stream = futures::stream::iter(reader.map(move |batch| {
            let batch = batch.map_err(|e| {
                Error::new(ErrorKind::DataInvalid, "Failed to decode Avro batch").with_source(e)
            })?;
            let batch_start_pos = current_row_pos;
            current_row_pos += batch.num_rows() as i64;
            let batch = hydrate(batch, batch_start_pos)?;
            let Some(deletes) = &position_deletes else {
                return Ok(batch);
            };
            let mask = BooleanArray::from_iter(
                (0..batch.num_rows())
                    .map(|index| Some(!deletes.contains(batch_start_pos as u64 + index as u64))),
            );
            Ok(filter_record_batch(&batch, &mask)?)
        }));
        if equality_deletes.is_empty() {
            return ArrowBatchReader::try_new(
                source_schema,
                stream,
                transformer,
                engine_projection,
            );
        }
        // Compare evolved Iceberg values before conversion to the engine's schema.
        let schema = delete_projection.ok_or_else(|| {
            Error::new(
                ErrorKind::DataInvalid,
                "Equality deletes require an Iceberg projection containing the equality fields",
            )
        })?;
        let batches = ArrowBatchReader::try_new(source_schema, stream, transformer, None)?;
        let output = batches.schema().clone();
        let stream = batches.map(move |batch| {
            let mut batch = batch?;
            for set in &equality_deletes {
                batch = set.filter_batch(batch, &schema)?;
            }
            Ok(batch)
        });
        ArrowBatchReader::try_new(output, stream, None, engine_projection)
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

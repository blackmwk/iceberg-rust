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

use arrow_array::RecordBatch;
use arrow_schema::{Schema as ArrowSchema, SchemaRef as ArrowSchemaRef};
use futures::StreamExt;
use iceberg::arrow::{
    ArrowBatchReader, ArrowReader, ArrowReaderOptions, ParquetReadOptions, RecordBatchTransformer,
};
use iceberg::formats::{FileReaderBuilder, ReaderBuilderContext};
use iceberg::metadata_columns::{
    RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER, RESERVED_FIELD_ID_POS,
    RESERVED_FIELD_ID_ROW_ID, is_metadata_field,
};
use iceberg::{Error, Result};
use parquet::arrow::{ParquetRecordBatchStreamBuilder, ProjectionMask};

/// Opens Parquet files as Arrow record batch streams.
pub struct ParquetReadBuilder;

impl FileReaderBuilder for ParquetReadBuilder {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;
    type Reader = ArrowBatchReader;

    async fn build(&self, context: ReaderBuilderContext<Self::Schema>) -> Result<Self::Reader> {
        let ReaderBuilderContext {
            input_file,
            file_size_in_bytes,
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
        let file_size_in_bytes = match file_size_in_bytes {
            Some(size) => size,
            None => input_file.metadata().await?.size,
        };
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
            file_size_in_bytes,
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
        let selected_row_groups = split
            .map(|range| ArrowReader::filter_row_groups_by_byte_range(builder.metadata(), range))
            .transpose()?;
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

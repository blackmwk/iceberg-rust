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
use iceberg::arrow::{ArrowBatchReader, ArrowReader, ArrowReaderOptions, RecordBatchTransformer};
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
        let input_file = &context.input_file;
        let projected_schema = &context.projected_schema;
        let file_size_in_bytes = match context.file_size_in_bytes {
            Some(size) => size,
            None => input_file.metadata().await?.size,
        };
        let file_read = input_file.reader().await?;
        let options = ArrowReaderOptions::for_parquet_read(&context)?;
        let (file_reader, metadata) = ArrowReader::build_parquet_reader(
            file_read,
            file_size_in_bytes,
            options.parquet_options().clone(),
            context
                .key_metadata
                .as_ref()
                .map(|metadata| metadata.as_bytes()),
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
            context.name_mapping.as_deref(),
            install_row_number,
        )?;
        let mut builder = ParquetRecordBatchStreamBuilder::new_with_metadata(file_reader, metadata);

        if let Some(schema) = projected_schema {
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
        if let Some(size) = options.batch_size() {
            builder = builder.with_batch_size(size);
        }
        // A physical leaf mask omits the virtual row number from the stream schema,
        // but the decoder still emits it. An unrestricted projection already includes it.
        let row_number = builder
            .schema()
            .fields()
            .last()
            .filter(|_| install_row_number)
            .cloned();
        let stream = ArrowReader::apply_parquet_filters(builder, &context, positional, &options)
            .await?
            .build()?;
        let transformer = context
            .projected_schema
            .map(|schema| RecordBatchTransformer::for_projection(schema, &context.id_to_constant))
            .transpose()?;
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
            context.engine_projection,
        )
    }
}

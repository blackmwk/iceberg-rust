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

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use arrow_array::builder::{Int32Builder, MapBuilder, StringBuilder};
use arrow_array::types::Int32Type;
use arrow_array::{
    ArrayRef, BinaryArray, BooleanArray, Date32Array, Decimal128Array, FixedSizeBinaryArray,
    Float32Array, Float64Array, Int16Array, Int32Array, Int64Array, ListArray, RecordBatch,
    StringArray, StructArray, Time64MicrosecondArray, TimestampMicrosecondArray,
};
use arrow_avro::writer::AvroWriter;
use arrow_schema::{DataType, Field, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef};
use arrow_select::concat::concat_batches;
use futures::TryStreamExt;
use iceberg::arrow::{coerce_batch_to_arrow_schema, schema_to_arrow_schema};
use iceberg::encryption::{AesKeySize, SecureKey, StandardKeyMetadata};
use iceberg::expr::Reference;
use iceberg::formats::avro::{AvroAppenderBuilder, AvroFormatModel};
use iceberg::formats::parquet::{ParquetAppenderBuilder, ParquetFormatModel, ParquetReaderBuilder};
use iceberg::formats::{
    AppenderBuilderContext, ClusteredWriter, ContentWriter, ContentWriterBuilder,
    ContentWriterConfig, DataWriterBuilder, EqualityDeleteWriterBuilder, FanoutWriter,
    FileAppender, FileAppenderBuilder, FileCreationMode, FileReaderBuilder, FormatModel,
    FormatModelRegistry, PartitionedWriter, PositionDeleteWriterBuilder, ReaderBuilderContext,
    RollingFileAppender,
};
use iceberg::io::{FileIO, LocalFsStorageFactory};
use iceberg::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalogBuilder};
use iceberg::metadata_columns::{RESERVED_COL_NAME_POS, get_metadata_field};
use iceberg::spec::{
    DataContentType, DataFileFormat, Datum, ListType, Literal, ManifestListWriter,
    ManifestWriterBuilder, MappedField, NameMapping, NestedField, NullOrder, PartitionKey,
    PartitionSpec, PrimitiveType, Schema, SchemaRef, SortDirection, SortField, SortOrder, Struct,
    StructType, Transform, Type,
};
use iceberg::transaction::{ApplyTransactionAction, Transaction};
use iceberg::writer::base_writer::position_delete_writer::position_delete_schema;
use iceberg::writer::file_writer::location_generator::{
    DefaultFileNameGenerator, DefaultLocationGenerator, FileNameGenerator, LocationGenerator,
};
use iceberg::{Catalog, CatalogBuilder, ErrorKind, NamespaceIdent, TableCreation};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use rstest::rstest;
use tempfile::TempDir;

fn format_registry() -> FormatModelRegistry {
    let registry = FormatModelRegistry::new();
    registry.register(ParquetFormatModel::new()).unwrap();
    registry.register(AvroFormatModel::new()).unwrap();
    registry
}

fn position_delete_arrow_schema() -> ArrowSchemaRef {
    Arc::new(schema_to_arrow_schema(&position_delete_schema()).unwrap())
}

fn simple_schema() -> SchemaRef {
    Arc::new(
        Schema::builder()
            .with_schema_id(1)
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                NestedField::optional(2, "name", Type::Primitive(PrimitiveType::String)).into(),
            ])
            .build()
            .unwrap(),
    )
}

fn simple_batch(schema: &Schema, ids: Vec<i32>, names: Vec<Option<&str>>) -> RecordBatch {
    let arrow_schema = Arc::new(schema_to_arrow_schema(schema).unwrap());
    RecordBatch::try_new(arrow_schema, vec![
        Arc::new(Int32Array::from(ids)),
        Arc::new(StringArray::from(names)),
    ])
    .unwrap()
}

fn id_sort_order(schema: &Schema) -> SortOrder {
    SortOrder::builder()
        .with_order_id(5)
        .with_sort_field(
            SortField::builder()
                .source_id(1)
                .transform(Transform::Identity)
                .direction(SortDirection::Ascending)
                .null_order(NullOrder::First)
                .build(),
        )
        .build(schema)
        .unwrap()
}

async fn read_metadata_value(
    file_io: &FileIO,
    format: DataFileFormat,
    path: &str,
    key: &str,
) -> Option<String> {
    let bytes = file_io.new_input(path).unwrap().read().await.unwrap();
    match format {
        DataFileFormat::Parquet => {
            let meta = ArrowReaderMetadata::load(&bytes, ArrowReaderOptions::default()).unwrap();
            meta.metadata()
                .file_metadata()
                .key_value_metadata()
                .and_then(|kvs| kvs.iter().find(|kv| kv.key == key))
                .and_then(|kv| kv.value.clone())
        }
        DataFileFormat::Avro => arrow_avro::reader::ReaderBuilder::new()
            .build(std::io::Cursor::new(bytes))
            .unwrap()
            .avro_header()
            .get(key)
            .map(|value| std::str::from_utf8(value).unwrap().to_owned()),
        other => panic!("unexpected format {other}"),
    }
}

#[test]
fn registry_rejects_duplicate_registration_and_schema_type_mismatch() {
    let registry = FormatModelRegistry::new();
    registry.register(ParquetFormatModel::new()).unwrap();

    let dup_err = registry.register(ParquetFormatModel::new()).unwrap_err();
    assert_eq!(dup_err.kind(), ErrorKind::DataInvalid);

    let schema_mismatch = registry
        .model::<RecordBatch, ()>(DataFileFormat::Parquet)
        .unwrap_err();
    assert_eq!(schema_mismatch.kind(), ErrorKind::DataInvalid);

    registry.register(AvroFormatModel::default()).unwrap();
    let missing_format = registry
        .model::<RecordBatch, ArrowSchemaRef>(DataFileFormat::Orc)
        .unwrap_err();
    assert_eq!(missing_format.kind(), ErrorKind::FeatureUnsupported);
    assert_eq!(
        missing_format.message(),
        format!(
            "Format model is not registered for format=orc and data_type={}. \
             Available formats for this data type are [avro, parquet].",
            std::any::type_name::<RecordBatch>()
        )
    );
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn data_writer_and_reader_builder_roundtrip_primitives_and_nested_types(
    #[case] format: DataFileFormat,
) {
    let schema = Arc::new(
        Schema::builder()
            .with_schema_id(1)
            .with_fields(vec![
                NestedField::required(1, "b", Type::Primitive(PrimitiveType::Boolean)).into(),
                NestedField::required(2, "i", Type::Primitive(PrimitiveType::Int)).into(),
                NestedField::optional(3, "l", Type::Primitive(PrimitiveType::Long)).into(),
                NestedField::required(4, "f", Type::Primitive(PrimitiveType::Float)).into(),
                NestedField::optional(5, "d", Type::Primitive(PrimitiveType::Double)).into(),
                NestedField::required(6, "dt", Type::Primitive(PrimitiveType::Date)).into(),
                NestedField::required(7, "tm", Type::Primitive(PrimitiveType::Time)).into(),
                NestedField::required(8, "ts", Type::Primitive(PrimitiveType::Timestamp)).into(),
                NestedField::required(9, "tstz", Type::Primitive(PrimitiveType::Timestamptz))
                    .into(),
                NestedField::optional(10, "s", Type::Primitive(PrimitiveType::String)).into(),
                NestedField::required(11, "bin", Type::Primitive(PrimitiveType::Binary)).into(),
                NestedField::required(12, "fix", Type::Primitive(PrimitiveType::Fixed(4))).into(),
                NestedField::required(13, "uid", Type::Primitive(PrimitiveType::Uuid)).into(),
                NestedField::required(
                    14,
                    "dec",
                    Type::Primitive(PrimitiveType::Decimal {
                        precision: 10,
                        scale: 2,
                    }),
                )
                .into(),
                NestedField::optional(
                    15,
                    "st",
                    Type::Struct(StructType::new(vec![
                        NestedField::required(16, "x", Type::Primitive(PrimitiveType::Int)).into(),
                        NestedField::optional(17, "y", Type::Primitive(PrimitiveType::String))
                            .into(),
                    ])),
                )
                .into(),
                NestedField::required(
                    18,
                    "lst",
                    Type::List(ListType::new(
                        NestedField::list_element(19, Type::Primitive(PrimitiveType::Int), false)
                            .into(),
                    )),
                )
                .into(),
                NestedField::required(
                    20,
                    "str_map",
                    Type::Map(iceberg::spec::MapType::new(
                        NestedField::map_key_element(21, Type::Primitive(PrimitiveType::String))
                            .into(),
                        NestedField::map_value_element(
                            22,
                            Type::Primitive(PrimitiveType::Int),
                            false,
                        )
                        .into(),
                    )),
                )
                .into(),
                NestedField::required(
                    23,
                    "int_map",
                    Type::Map(iceberg::spec::MapType::new(
                        NestedField::map_key_element(24, Type::Primitive(PrimitiveType::Int))
                            .into(),
                        NestedField::map_value_element(
                            25,
                            Type::Primitive(PrimitiveType::String),
                            true,
                        )
                        .into(),
                    )),
                )
                .into(),
            ])
            .build()
            .unwrap(),
    );

    let arrow_schema = Arc::new(schema_to_arrow_schema(&schema).unwrap());
    let DataType::Struct(st_fields) = arrow_schema.field(14).data_type().clone() else {
        unreachable!()
    };
    let DataType::List(lst_elem) = arrow_schema.field(15).data_type().clone() else {
        unreachable!()
    };

    let st_arr = StructArray::try_new(
        st_fields,
        vec![
            Arc::new(Int32Array::from(vec![10, 20])),
            Arc::new(StringArray::from(vec![Some("nested"), None])),
        ],
        None,
    )
    .unwrap();

    let raw_list = ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
        Some(vec![Some(1), None, Some(3)]),
        Some(vec![]),
    ]);
    let (_, offsets, values, nulls) = raw_list.into_parts();
    let lst_arr = ListArray::new(lst_elem, offsets, values, nulls);

    let mut str_map_builder = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
    str_map_builder.keys().append_value("k1");
    str_map_builder.values().append_value(100);
    str_map_builder.append(true).unwrap();
    str_map_builder.append(true).unwrap();
    let str_map_raw = str_map_builder.finish();

    let mut int_map_builder = MapBuilder::new(None, Int32Builder::new(), StringBuilder::new());
    int_map_builder.keys().append_value(7);
    int_map_builder.values().append_value("seven");
    int_map_builder.append(true).unwrap();
    int_map_builder.keys().append_value(8);
    int_map_builder.values().append_value("eight");
    int_map_builder.append(true).unwrap();
    let int_map_raw = int_map_builder.finish();

    let dec_arr = Decimal128Array::from(vec![12345i128, -99i128])
        .with_precision_and_scale(10, 2)
        .unwrap();

    let input_cols: Vec<ArrayRef> = vec![
        Arc::new(BooleanArray::from(vec![true, false])),
        Arc::new(Int32Array::from(vec![1, 2])),
        Arc::new(Int64Array::from(vec![Some(1000), None])),
        Arc::new(Float32Array::from(vec![1.5f32, -2.5f32])),
        Arc::new(Float64Array::from(vec![None, Some(3.25f64)])),
        Arc::new(Date32Array::from(vec![19000, 19001])),
        Arc::new(Time64MicrosecondArray::from(vec![1_000_000, 2_000_000])),
        Arc::new(TimestampMicrosecondArray::from(vec![
            1_700_000_000_000_000,
            1_700_000_001_000_000,
        ])),
        Arc::new(
            TimestampMicrosecondArray::from(vec![1_700_000_000_000_000, 1_700_000_001_000_000])
                .with_timezone("+00:00"),
        ),
        Arc::new(StringArray::from(vec![Some("alpha"), None])),
        Arc::new(BinaryArray::from(vec![b"ab".as_slice(), b"cd".as_slice()])),
        Arc::new(FixedSizeBinaryArray::try_from_iter(vec![b"1234", b"5678"].into_iter()).unwrap()),
        Arc::new(
            FixedSizeBinaryArray::try_from_iter(
                vec![[1u8; 16].as_slice(), [2u8; 16].as_slice()].into_iter(),
            )
            .unwrap(),
        ),
        Arc::new(dec_arr),
        Arc::new(st_arr),
        Arc::new(lst_arr),
        Arc::new(str_map_raw),
        Arc::new(int_map_raw),
    ];
    let raw_schema = Arc::new(ArrowSchema::new(
        arrow_schema
            .fields()
            .iter()
            .zip(&input_cols)
            .map(|(f, c)| Field::new(f.name(), c.data_type().clone(), f.is_nullable()))
            .collect::<Vec<_>>(),
    ));
    let input_batch = RecordBatch::try_new(raw_schema, input_cols).unwrap();

    let file_io = FileIO::new_with_memory();
    let path = format!("memory:///roundtrip/all_types.{format}");
    let registry = format_registry();

    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path),
        )
        .unwrap()
        .schema(schema.clone())
        .build()
        .await
        .unwrap();
    writer.write(&input_batch).await.unwrap();
    let data_file = writer.close().await.unwrap();
    assert_eq!(data_file.file_format(), format);
    assert_eq!(data_file.record_count(), 2);

    let batches: Vec<RecordBatch> = registry
        .reader_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            ReaderBuilderContext::new(file_io.new_input(&path).unwrap()),
        )
        .unwrap()
        .project(schema.clone())
        .build()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let actual = concat_batches(&arrow_schema, &batches).unwrap();
    let expected = coerce_batch_to_arrow_schema(&input_batch, &arrow_schema, None)
        .unwrap()
        .into_owned();
    assert_eq!(actual, expected);
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn data_writer_coerces_engine_schema_and_engine_projection_widens_output(
    #[case] format: DataFileFormat,
) {
    let schema = simple_schema();
    let write_engine_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int16, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(write_engine_schema.clone(), vec![
        Arc::new(Int16Array::from(vec![7i16, 8, 9])),
        Arc::new(StringArray::from(vec![Some("a"), None, Some("c")])),
    ])
    .unwrap();

    let file_io = FileIO::new_with_memory();
    let path = format!("memory:///engine_schema/data.{format}");
    let registry = format_registry();

    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path),
        )
        .unwrap()
        .schema(schema.clone())
        .engine_schema(write_engine_schema)
        .build()
        .await
        .unwrap();
    writer.write(&batch).await.unwrap();
    writer.close().await.unwrap();

    let read_engine_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::LargeUtf8, true),
    ]));
    let reader = registry
        .reader_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            ReaderBuilderContext::new(file_io.new_input(&path).unwrap()),
        )
        .unwrap()
        .project(schema)
        .engine_projection(read_engine_schema.clone())
        .build()
        .await
        .unwrap();
    assert_eq!(reader.schema(), &read_engine_schema);
    let batches: Vec<RecordBatch> = reader.try_collect().await.unwrap();
    let actual = concat_batches(&read_engine_schema, &batches).unwrap();
    let expected = RecordBatch::try_new(read_engine_schema, vec![
        Arc::new(Int64Array::from(vec![7i64, 8, 9])),
        Arc::new(arrow_array::LargeStringArray::from(vec![
            Some("a"),
            None,
            Some("c"),
        ])),
    ])
    .unwrap();
    assert_eq!(actual, expected);
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn data_writer_empty_file_roundtrips_zero_rows(#[case] format: DataFileFormat) {
    let schema = simple_schema();
    let file_io = FileIO::new_with_memory();
    let path = format!("memory:///empty/file.{format}");
    let registry = format_registry();

    let writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path),
        )
        .unwrap()
        .schema(schema.clone())
        .build()
        .await
        .unwrap();
    let df = writer.close().await.unwrap();
    assert_eq!(df.record_count(), 0);
    assert!(df.file_size_in_bytes() > 0);

    let reader = registry
        .reader_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            ReaderBuilderContext::new(file_io.new_input(&path).unwrap()),
        )
        .unwrap()
        .project(schema.clone())
        .build()
        .await
        .unwrap();
    assert_eq!(
        reader.schema(),
        &Arc::new(schema_to_arrow_schema(&schema).unwrap())
    );
    let batches: Vec<RecordBatch> = reader.try_collect().await.unwrap();
    let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows, 0);
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn data_writer_partition_validation_and_metadata(#[case] format: DataFileFormat) {
    let schema = simple_schema();
    let file_io = FileIO::new_with_memory();
    let registry = format_registry();

    let no_schema_err = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), "memory:///err/no_schema"),
        )
        .unwrap()
        .build()
        .await
        .unwrap_err();
    assert_eq!(no_schema_err.kind(), ErrorKind::DataInvalid);

    let part_spec = PartitionSpec::builder(schema.clone())
        .with_spec_id(3)
        .add_partition_field("id", "id_part", Transform::Identity)
        .unwrap()
        .build()
        .unwrap();

    let missing_part_err = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), "memory:///err/missing_part"),
        )
        .unwrap()
        .schema(schema.clone())
        .spec(part_spec.clone())
        .build()
        .await
        .unwrap_err();
    assert_eq!(missing_part_err.kind(), ErrorKind::DataInvalid);

    let path = format!("memory:///ok/part.{format}");
    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path),
        )
        .unwrap()
        .schema(schema.clone())
        .spec(part_spec)
        .partition(Struct::from_iter([Some(Literal::int(42))]))
        .sort_order(id_sort_order(&schema))
        .build()
        .await
        .unwrap();
    writer
        .write(&simple_batch(&schema, vec![42], vec![Some("x")]))
        .await
        .unwrap();
    let df = writer.close().await.unwrap();
    assert_eq!(df.partition(), &Struct::from_iter([Some(Literal::int(42))]));
    assert_eq!(df.sort_order_id(), Some(5));
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn reader_builder_projects_evolves_types_and_injects_constants(
    #[case] format: DataFileFormat,
) {
    let write_schema = simple_schema();
    let file_io = FileIO::new_with_memory();
    let path = format!("memory:///evolve/data.{format}");
    let registry = format_registry();

    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path),
        )
        .unwrap()
        .schema(write_schema.clone())
        .build()
        .await
        .unwrap();
    writer
        .write(&simple_batch(&write_schema, vec![10, 20], vec![
            Some("ten"),
            Some("twenty"),
        ]))
        .await
        .unwrap();
    writer.close().await.unwrap();

    let pos_field = get_metadata_field(iceberg::metadata_columns::RESERVED_FIELD_ID_POS)
        .unwrap()
        .clone();
    let read_schema = Arc::new(
        Schema::builder()
            .with_schema_id(2)
            .with_fields(vec![
                NestedField::optional(2, "name", Type::Primitive(PrimitiveType::String)).into(),
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                NestedField::required(3, "added_def", Type::Primitive(PrimitiveType::Int))
                    .with_initial_default(Literal::int(99))
                    .into(),
                NestedField::optional(4, "added_opt", Type::Primitive(PrimitiveType::String))
                    .into(),
                NestedField::required(5, "const_col", Type::Primitive(PrimitiveType::String))
                    .into(),
                pos_field,
            ])
            .build()
            .unwrap(),
    );

    let reader = registry
        .reader_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            ReaderBuilderContext::new(file_io.new_input(&path).unwrap()),
        )
        .unwrap()
        .project(read_schema.clone())
        .id_to_constant(HashMap::from([
            (1, Literal::long(-1)),
            (5, Literal::string("US")),
        ]))
        .build()
        .await
        .unwrap();
    let output_schema = reader.schema().clone();
    let batches: Vec<RecordBatch> = reader.try_collect().await.unwrap();
    for batch in &batches {
        assert_eq!(batch.schema(), output_schema);
    }
    let expected_arrow = Arc::new(schema_to_arrow_schema(&read_schema).unwrap());
    let actual = concat_batches(&expected_arrow, &batches).unwrap();
    let expected = RecordBatch::try_new(expected_arrow, vec![
        Arc::new(StringArray::from(vec![Some("ten"), Some("twenty")])),
        Arc::new(Int64Array::from(vec![10i64, 20])),
        Arc::new(Int32Array::from(vec![99, 99])),
        Arc::new(StringArray::from(vec![None::<&str>, None])),
        Arc::new(StringArray::from(vec!["US", "US"])),
        Arc::new(Int64Array::from(vec![0i64, 1])),
    ])
    .unwrap();
    assert_eq!(actual, expected);

    let added_and_pos = Schema::builder()
        .with_fields([
            read_schema.field_by_name("added_def").unwrap().clone(),
            read_schema
                .field_by_name(RESERVED_COL_NAME_POS)
                .unwrap()
                .clone(),
        ])
        .build()
        .unwrap();
    let reader = registry
        .reader_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            ReaderBuilderContext::new(file_io.new_input(&path).unwrap()),
        )
        .unwrap()
        .project(Arc::new(added_and_pos))
        .build()
        .await
        .unwrap();
    let output_schema = reader.schema().clone();
    let batches: Vec<RecordBatch> = reader.try_collect().await.unwrap();
    let actual = concat_batches(&output_schema, &batches).unwrap();
    assert_eq!(
        actual.columns(),
        expected.project(&[2, 5]).unwrap().columns()
    );
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn equality_delete_writer_sets_metadata_and_validates_field_ids(
    #[case] format: DataFileFormat,
) {
    let schema = Arc::new(
        Schema::builder()
            .with_schema_id(1)
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                NestedField::optional(2, "score", Type::Primitive(PrimitiveType::Double)).into(),
            ])
            .build()
            .unwrap(),
    );
    let file_io = FileIO::new_with_memory();
    let registry = format_registry();

    for bad_ids in [vec![], vec![1, 1], vec![99], vec![2]] {
        let err = registry
            .equality_delete_write_builder::<RecordBatch, ArrowSchemaRef>(
                format,
                AppenderBuilderContext::new(file_io.clone(), "memory:///eq/bad"),
            )
            .unwrap()
            .schema(schema.clone())
            .equality_field_ids(bad_ids)
            .build()
            .await
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DataInvalid);
    }

    let eq_schema = simple_schema();
    let path = format!("memory:///eq/good.{format}");
    let mut writer = registry
        .equality_delete_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path),
        )
        .unwrap()
        .schema(eq_schema.clone())
        .equality_field_ids([1, 2])
        .build()
        .await
        .unwrap();
    let batch = simple_batch(&eq_schema, vec![5, 6], vec![Some("e1"), Some("e2")]);
    writer.write(&batch).await.unwrap();
    let df = writer.close().await.unwrap();

    assert_eq!(df.content_type(), DataContentType::EqualityDeletes);
    assert_eq!(df.file_format(), format);
    assert_eq!(df.equality_ids(), Some(vec![1, 2]));
    assert_eq!(
        read_metadata_value(&file_io, format, &path, "delete-type").await,
        Some("equality".to_string())
    );
    assert_eq!(
        read_metadata_value(&file_io, format, &path, "delete-field-ids").await,
        Some("1, 2".to_string())
    );
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn position_delete_writer_roundtrips_and_populates_referenced_data_file(
    #[case] format: DataFileFormat,
) {
    let file_io = FileIO::new_with_memory();
    let registry = format_registry();
    let single_path = format!("memory:///pos/single.{format}");

    let mut single_writer = registry
        .position_delete_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &single_path),
        )
        .unwrap()
        .build()
        .await
        .unwrap();

    let bad_batch = simple_batch(&simple_schema(), vec![1], vec![Some("x")]);
    assert_eq!(
        single_writer.write(&bad_batch).await.unwrap_err().kind(),
        ErrorKind::DataInvalid
    );

    let single_batch = RecordBatch::try_new(position_delete_arrow_schema(), vec![
        Arc::new(StringArray::from(vec![
            "memory:///data/f1.parquet",
            "memory:///data/f1.parquet",
        ])),
        Arc::new(Int64Array::from(vec![1i64, 4])),
    ])
    .unwrap();
    single_writer.write(&single_batch).await.unwrap();
    let single_df = single_writer.close().await.unwrap();

    assert_eq!(single_df.content_type(), DataContentType::PositionDeletes);
    assert_eq!(single_df.file_format(), format);
    assert_eq!(
        single_df.referenced_data_file(),
        Some("memory:///data/f1.parquet".to_string())
    );
    assert_eq!(
        read_metadata_value(&file_io, format, &single_path, "delete-type").await,
        Some("position".to_string())
    );

    let multi_path = format!("memory:///pos/multi.{format}");
    let mut multi_writer = registry
        .position_delete_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &multi_path),
        )
        .unwrap()
        .build()
        .await
        .unwrap();
    let multi_batch = RecordBatch::try_new(position_delete_arrow_schema(), vec![
        Arc::new(StringArray::from(vec![
            "memory:///data/f1.parquet",
            "memory:///data/f2.parquet",
        ])),
        Arc::new(Int64Array::from(vec![0i64, 2])),
    ])
    .unwrap();
    multi_writer.write(&multi_batch).await.unwrap();
    let multi_df = multi_writer.close().await.unwrap();
    assert_eq!(multi_df.referenced_data_file(), None);
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn writer_overwrite_default_rejects_existing_file_and_overwrite_replaces_it(
    #[case] format: DataFileFormat,
) {
    let schema = simple_schema();
    let file_io = FileIO::new_with_memory();
    let path = format!("memory:///overwrite/data.{format}");
    let registry = format_registry();

    let mut w1 = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path),
        )
        .unwrap()
        .schema(schema.clone())
        .build()
        .await
        .unwrap();
    w1.write(&simple_batch(&schema, vec![1], vec![Some("first")]))
        .await
        .unwrap();
    w1.close().await.unwrap();

    let err = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path),
        )
        .unwrap()
        .schema(schema.clone())
        .build()
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::PreconditionFailed);

    let mut w2 = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path),
        )
        .unwrap()
        .schema(schema.clone())
        .overwrite()
        .build()
        .await
        .unwrap();
    let replacement = simple_batch(&schema, vec![2, 3], vec![Some("second"), Some("third")]);
    w2.write(&replacement).await.unwrap();
    w2.close().await.unwrap();

    let read_batches: Vec<RecordBatch> = registry
        .reader_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            ReaderBuilderContext::new(file_io.new_input(&path).unwrap()),
        )
        .unwrap()
        .project(schema)
        .build()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let actual = concat_batches(&replacement.schema(), &read_batches).unwrap();
    assert_eq!(actual, replacement);
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet, "write.parquet.compression-codec", "snappy")]
#[case::avro(DataFileFormat::Avro, "write.avro.compression-codec", "snappy")]
#[tokio::test]
async fn writer_properties_and_custom_file_metadata_persist(
    #[case] format: DataFileFormat,
    #[case] codec_key: &str,
    #[case] codec_val: &str,
) {
    let schema = simple_schema();
    let file_io = FileIO::new_with_memory();
    let path = format!("memory:///props/data.{format}");
    let registry = format_registry();
    let schema_metadata = r#"{"type":"struct","schema-id":1,"fields":[
        {"id":1,"name":"id","required":true,"type":"int"},
        {"id":2,"name":"name","required":false,"type":"string"}]}"#;

    let mut context = AppenderBuilderContext::new(file_io.clone(), &path);
    context.properties = HashMap::from([(codec_key.into(), "not_a_codec".into())]);
    let bad_err = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(format, context.clone())
        .unwrap()
        .schema(schema.clone())
        .build()
        .await
        .unwrap_err();
    assert_eq!(bad_err.kind(), ErrorKind::DataInvalid);

    let bad_delete_codec = registry
        .position_delete_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path),
        )
        .unwrap()
        .set(codec_key, codec_val)
        .set(
            format!("write.delete.{format}.compression-codec"),
            "not_a_codec",
        )
        .build()
        .await
        .unwrap_err();
    assert_eq!(bad_delete_codec.kind(), ErrorKind::DataInvalid);

    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(format, context)
        .unwrap()
        .schema(schema.clone())
        .set(codec_key, codec_val)
        .set("unknown.custom.property", "ignored")
        .meta("iceberg.schema", schema_metadata)
        .meta("tck.meta.k1", "v1")
        .meta_all([("tck.meta.k2", "v2")])
        .build()
        .await
        .unwrap();
    writer
        .write(&simple_batch(&schema, vec![1], vec![Some("ok")]))
        .await
        .unwrap();
    writer.close().await.unwrap();

    assert_eq!(
        read_metadata_value(&file_io, format, &path, "iceberg.schema")
            .await
            .as_deref(),
        Some(schema_metadata)
    );
    assert_eq!(
        read_metadata_value(&file_io, format, &path, "tck.meta.k1").await,
        Some("v1".to_string())
    );
    assert_eq!(
        read_metadata_value(&file_io, format, &path, "tck.meta.k2").await,
        Some("v2".to_string())
    );
    if format == DataFileFormat::Avro {
        assert_eq!(
            read_metadata_value(&file_io, format, &path, "avro.codec").await,
            Some("snappy".to_string())
        );
    }
}

#[tokio::test]
async fn registry_reader_uses_context_properties_and_allows_overrides() -> iceberg::Result<()> {
    let registry = format_registry();
    let format = DataFileFormat::Parquet;
    let io = FileIO::new_with_memory();
    let path = "memory:///props/batches.parquet";
    let schema = simple_schema();
    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(io.clone(), path),
        )?
        .schema(schema.clone())
        .build()
        .await?;
    writer
        .write(&simple_batch(&schema, vec![1, 2, 3], vec![None; 3]))
        .await?;
    writer.close().await?;

    let key = "read.parquet.vectorization.batch-size";
    for (override_size, expected) in [(None, vec![2, 1]), (Some("1"), vec![1, 1, 1])] {
        let mut context = ReaderBuilderContext::new(io.new_input(path)?);
        context.properties = HashMap::from([(key.into(), "2".into())]);
        let mut builder =
            registry.reader_builder::<RecordBatch, ArrowSchemaRef>(format, context)?;
        if let Some(size) = override_size {
            builder = builder.set(key, size);
        }
        let sizes: Vec<_> = builder
            .build()
            .await?
            .map_ok(|batch| batch.num_rows())
            .try_collect()
            .await?;
        assert_eq!(sizes, expected);
    }
    Ok(())
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn data_writer_rejects_aad_prefix_without_key(#[case] format: DataFileFormat) {
    let context = AppenderBuilderContext::new(
        FileIO::new_with_memory(),
        format!("memory:///enc/missing-key.{format}"),
    );
    let err = format_registry()
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(format, context)
        .unwrap()
        .schema(simple_schema())
        .with_aad_prefix(b"prefix".as_slice())
        .build()
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::DataInvalid);
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn encrypted_data_writer_roundtrips_and_rejects_plaintext_reads(
    #[case] format: DataFileFormat,
) {
    let schema = simple_schema();
    let batch = simple_batch(&schema, vec![101, 202], vec![Some("secret"), Some("rows")]);
    let file_io = FileIO::new_with_memory();
    let registry = format_registry();

    let path_km = format!("memory:///enc/km.{format}");
    let km = StandardKeyMetadata::try_new(b"0123456789abcdef")
        .unwrap()
        .with_aad_prefix(b"aad-prefix-12345");
    let mut w1 = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path_km),
        )
        .unwrap()
        .schema(schema.clone())
        .key_metadata(km)
        .build()
        .await
        .unwrap();
    w1.write(&batch).await.unwrap();
    let df1 = w1.close().await.unwrap();
    let saved_km1 = df1
        .key_metadata()
        .expect("encrypted DataFile must have key_metadata");

    let plain_attempt = registry
        .reader_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            ReaderBuilderContext::new(file_io.new_input(&path_km).unwrap()),
        )
        .unwrap()
        .project(schema.clone())
        .build()
        .await;
    assert!(plain_attempt.is_err());

    let decrypted1: Vec<RecordBatch> = registry
        .reader_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            ReaderBuilderContext::new(file_io.new_input(&path_km).unwrap()),
        )
        .unwrap()
        .project(schema.clone())
        .with_key_metadata(saved_km1)
        .build()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(concat_batches(&batch.schema(), &decrypted1).unwrap(), batch);

    let path_raw = format!("memory:///enc/raw.{format}");
    let mut w2 = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path_raw),
        )
        .unwrap()
        .schema(schema.clone())
        .with_file_encryption_key(SecureKey::new(b"fedcba9876543210").unwrap())
        .with_aad_prefix(b"raw-aad-prefix!!".as_slice())
        .build()
        .await
        .unwrap();
    w2.write(&batch).await.unwrap();
    let df2 = w2.close().await.unwrap();

    let decrypted2: Vec<RecordBatch> = registry
        .reader_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            ReaderBuilderContext::new(file_io.new_input(&path_raw).unwrap()),
        )
        .unwrap()
        .project(schema)
        .with_key_metadata(df2.key_metadata().unwrap())
        .build()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(concat_batches(&batch.schema(), &decrypted2).unwrap(), batch);
}

#[rstest]
#[tokio::test]
async fn abort_after_write_error_discards_partial_output(
    #[values(DataFileFormat::Parquet, DataFileFormat::Avro)] format: DataFileFormat,
) -> iceberg::Result<()> {
    let dir = TempDir::new().unwrap();
    let path = format!("file://{}/data.{format}", dir.path().display());
    let io = FileIO::new_with_fs();
    let registry = format_registry();
    let schema = simple_schema();
    let builder = || {
        registry
            .data_write_builder::<RecordBatch, ArrowSchemaRef>(
                format,
                AppenderBuilderContext::new(io.clone(), &path),
            )
            .unwrap()
            .schema(schema.clone())
            .set("write.parquet.row-group-size-bytes", "1")
    };
    let batch = simple_batch(&schema, (0..2048).collect(), vec![Some("row"); 2048]);
    let mut writer = builder().engine_schema(batch.schema()).build().await?;
    writer.write(&batch).await?;
    if format == DataFileFormat::Parquet {
        assert!(io.new_output(&path)?.exists().await?);
    }
    let err = writer.write(&batch.project(&[0])?).await.unwrap_err();
    assert_eq!(err.kind(), ErrorKind::DataInvalid);
    writer.abort().await?;
    assert!(!io.new_output(&path)?.exists().await?);

    io.new_output(&path)?.write("existing".into()).await?;
    builder().overwrite().build().await?.abort().await?;
    assert_eq!(io.new_input(&path)?.read().await?, "existing");
    Ok(())
}

async fn write_split_fixture(format: DataFileFormat) -> (FileIO, String, u64) {
    let schema = simple_schema();
    let file_io = FileIO::new_with_memory();
    let path = format!("memory:///splits/data.{format}");
    let registry = format_registry();

    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(file_io.clone(), &path),
        )
        .unwrap()
        .schema(schema.clone())
        .set("write.parquet.row-group-size-bytes", "64")
        .set("write.avro.compression-codec", "uncompressed")
        .build()
        .await
        .unwrap();

    for chunk in 0..5 {
        let base = chunk * 20;
        let ids: Vec<i32> = (base..base + 20).collect();
        let names: Vec<String> = ids.iter().map(|i| format!("row-{i:03}")).collect();
        let name_refs: Vec<Option<&str>> = names.iter().map(|s| Some(s.as_str())).collect();
        writer
            .write(&simple_batch(&schema, ids, name_refs))
            .await
            .unwrap();
    }
    let df = writer.close().await.unwrap();
    (file_io, path, df.file_size_in_bytes())
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn reader_builder_split_reads_partition_file_without_duplicates_or_gaps(
    #[case] format: DataFileFormat,
) {
    let (file_io, path, total_len) = write_split_fixture(format).await;
    let registry = format_registry();

    let pos_field = get_metadata_field(iceberg::metadata_columns::RESERVED_FIELD_ID_POS)
        .unwrap()
        .clone();
    let read_schema = Arc::new(
        Schema::builder()
            .with_schema_id(1)
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                pos_field,
            ])
            .build()
            .unwrap(),
    );

    let open_split = |range| {
        let context = ReaderBuilderContext::new(file_io.new_input(&path).unwrap());
        registry
            .reader_builder::<RecordBatch, ArrowSchemaRef>(format, context)
            .unwrap()
            .project(read_schema.clone())
            .split(range)
            .batch_size(7)
            .build()
    };
    let mut empty = open_split(0..0).await.unwrap();
    assert!(empty.try_next().await.unwrap().is_none());

    let step = (total_len / 4).max(1);
    let mut collected_ids = Vec::new();
    let mut collected_pos = Vec::new();
    let mut start = 0u64;
    while start < total_len {
        let end = (start + step).min(total_len);
        let reader = open_split(start..end).await.unwrap();
        let output_schema = reader.schema().clone();
        let batches: Vec<RecordBatch> = reader.try_collect().await.unwrap();
        for b in batches {
            assert_eq!(b.schema(), output_schema);
            let ids = b
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values();
            let pos = b
                .column_by_name(RESERVED_COL_NAME_POS)
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values();
            collected_ids.extend_from_slice(ids);
            collected_pos.extend_from_slice(pos);
        }
        start = end;
    }

    let expected_ids: Vec<i32> = (0..100).collect();
    let expected_pos: Vec<i64> = expected_ids.iter().copied().map(i64::from).collect();
    assert_eq!(collected_ids, expected_ids);
    assert_eq!(collected_pos, expected_pos);
}

#[rstest]
#[tokio::test]
async fn scan_applies_position_deletes_across_splits_without_returning_pos(
    #[values(DataFileFormat::Parquet, DataFileFormat::Avro)] format: DataFileFormat,
) -> iceberg::Result<()> {
    use iceberg::arrow::ArrowReaderBuilder;
    use iceberg::scan::{FileScanTask, FileScanTaskDeleteFile};

    let (io, path, len) = write_split_fixture(format).await;
    let registry = format_registry();
    let deleted = [0, 7, 19, 20, 73, 99];
    let mut writer = registry
        .position_delete_write_builder::<RecordBatch, ArrowSchemaRef>(
            DataFileFormat::Avro,
            AppenderBuilderContext::new(io.clone(), "memory:///splits/delete.avro"),
        )?
        .build()
        .await?;
    writer
        .write(&RecordBatch::try_new(
            position_delete_arrow_schema(),
            vec![
                Arc::new(StringArray::from(vec![path.as_str(); deleted.len()])),
                Arc::new(Int64Array::from(deleted.to_vec())),
            ],
        )?)
        .await?;
    let file = writer.close().await?;
    let delete = FileScanTaskDeleteFile::builder()
        .with_file_path(file.file_path().to_string())
        .with_file_size_in_bytes(file.file_size_in_bytes())
        .with_file_type(DataContentType::PositionDeletes)
        .with_file_format(DataFileFormat::Avro)
        .with_partition_spec_id(0)
        .build()?;
    let step = len.div_ceil(4);
    let tasks = (0..len).step_by(step as usize).map(move |start| {
        FileScanTask::builder()
            .with_file_size_in_bytes(len)
            .with_start(start)
            .with_length(step.min(len - start))
            .with_data_file_path(path.clone())
            .with_data_file_format(format)
            .with_schema(simple_schema())
            .with_project_field_ids(vec![1])
            .with_deletes(vec![delete.clone()])
            .with_case_sensitive(true)
            .build()
    });
    let batches: Vec<RecordBatch> = ArrowReaderBuilder::new(io, iceberg::Runtime::current())
        .with_format_model_registry(registry)
        .with_options(
            iceberg::arrow::ArrowReaderOptions::builder()
                .with_batch_size(7)
                .build(),
        )
        .build()
        .read(Box::pin(futures::stream::iter(tasks)))?
        .stream()
        .try_collect()
        .await?;
    let mut ids = Vec::new();
    for batch in batches {
        assert_eq!(batch.num_columns(), 1);
        ids.extend_from_slice(
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values(),
        );
    }
    ids.sort_unstable();
    let expected: Vec<i32> = (0..100)
        .filter(|&id| !deleted.contains(&i64::from(id)))
        .collect();
    assert_eq!(ids, expected);
    Ok(())
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn zero_start_and_length_scan_the_whole_file(
    #[case] format: DataFileFormat,
) -> iceberg::Result<()> {
    use iceberg::arrow::ArrowReaderBuilder;
    use iceberg::scan::FileScanTask;

    let io = FileIO::new_with_memory();
    let registry = format_registry();
    let path = format!("memory:///splits/whole.{format}");
    let schema = simple_schema();
    let batch = simple_batch(&schema, vec![1, 2], vec![None; 2]);
    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            AppenderBuilderContext::new(io.clone(), &path),
        )?
        .schema(schema.clone())
        .build()
        .await?;
    writer.write(&batch).await?;
    let file = writer.close().await?;
    let task = FileScanTask::builder()
        .with_file_size_in_bytes(file.file_size_in_bytes())
        .with_start(0)
        .with_length(0)
        .with_data_file_path(path)
        .with_data_file_format(format)
        .with_schema(schema)
        .with_project_field_ids(vec![1, 2])
        .with_case_sensitive(true)
        .build()?;
    let batches: Vec<RecordBatch> = ArrowReaderBuilder::new(io, iceberg::Runtime::current())
        .with_format_model_registry(registry)
        .build()
        .read(Box::pin(futures::stream::iter([Ok(task)])))?
        .stream()
        .try_collect()
        .await?;
    assert_eq!(concat_batches(&batch.schema(), &batches)?, batch);
    Ok(())
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn reader_builder_resolves_files_without_field_ids_via_name_mapping_and_fallback(
    #[case] format: DataFileFormat,
) {
    let raw_arrow_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("legacy_name", DataType::Utf8, true),
        Field::new("legacy_id", DataType::Int32, false),
    ]));
    let raw_batch = RecordBatch::try_new(raw_arrow_schema.clone(), vec![
        Arc::new(StringArray::from(vec![Some("alpha"), Some("beta")])),
        Arc::new(Int32Array::from(vec![11, 22])),
    ])
    .unwrap();

    let file_io = FileIO::new_with_memory();
    let path = format!("memory:///noid/file.{format}");
    let bytes = match format {
        DataFileFormat::Parquet => {
            let mut buf = Vec::new();
            let mut pw = ArrowWriter::try_new(&mut buf, raw_arrow_schema.clone(), None).unwrap();
            pw.write(&raw_batch).unwrap();
            pw.close().unwrap();
            buf
        }
        DataFileFormat::Avro => {
            let mut aw = AvroWriter::new(Vec::new(), raw_arrow_schema.as_ref().clone()).unwrap();
            aw.write(&raw_batch).unwrap();
            aw.finish().unwrap();
            aw.into_inner()
        }
        other => panic!("unexpected {other}"),
    };
    file_io
        .new_output(&path)
        .unwrap()
        .write(bytes.into())
        .await
        .unwrap();

    let mapped_schema = Arc::new(
        Schema::builder()
            .with_schema_id(1)
            .with_fields(vec![
                NestedField::required(10, "id", Type::Primitive(PrimitiveType::Int)).into(),
                NestedField::optional(20, "name", Type::Primitive(PrimitiveType::String)).into(),
            ])
            .build()
            .unwrap(),
    );
    let name_mapping = Arc::new(NameMapping::new(vec![
        MappedField::new(Some(10), vec!["legacy_id".to_string()], vec![]),
        MappedField::new(Some(20), vec!["legacy_name".to_string()], vec![]),
    ]));

    let registry = format_registry();
    let mapped_batches: Vec<RecordBatch> = registry
        .reader_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            ReaderBuilderContext::new(file_io.new_input(&path).unwrap()),
        )
        .unwrap()
        .project(mapped_schema.clone())
        .with_name_mapping(name_mapping)
        .build()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let expected_mapped = simple_batch(&mapped_schema, vec![11, 22], vec![
        Some("alpha"),
        Some("beta"),
    ]);
    assert_eq!(
        concat_batches(&expected_mapped.schema(), &mapped_batches).unwrap(),
        expected_mapped
    );

    let fallback_schema = Arc::new(
        Schema::builder()
            .with_schema_id(1)
            .with_fields(vec![
                NestedField::optional(1, "c1", Type::Primitive(PrimitiveType::String)).into(),
                NestedField::required(2, "c2", Type::Primitive(PrimitiveType::Int)).into(),
            ])
            .build()
            .unwrap(),
    );
    let fallback_batches: Vec<RecordBatch> = registry
        .reader_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            ReaderBuilderContext::new(file_io.new_input(&path).unwrap()),
        )
        .unwrap()
        .project(fallback_schema.clone())
        .build()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let expected_fallback_arrow = Arc::new(schema_to_arrow_schema(&fallback_schema).unwrap());
    let expected_fallback = RecordBatch::try_new(expected_fallback_arrow.clone(), vec![
        Arc::new(StringArray::from(vec![Some("alpha"), Some("beta")])),
        Arc::new(Int32Array::from(vec![11, 22])),
    ])
    .unwrap();
    assert_eq!(
        concat_batches(&expected_fallback_arrow, &fallback_batches).unwrap(),
        expected_fallback
    );
}

#[rstest]
#[case::parquet(ParquetAppenderBuilder)]
#[case::avro(AvroAppenderBuilder)]
#[tokio::test]
async fn appender_builder_uses_the_storage_from_each_context(
    #[case] builder: impl FileAppenderBuilder<Data = RecordBatch, Schema = ArrowSchemaRef>,
) -> iceberg::Result<()> {
    let path = "memory:///data";
    let first = FileIO::new_with_memory();
    let second = FileIO::new_with_memory();
    let mut context = AppenderBuilderContext::new(first.clone(), path);
    context.schema = Some(simple_schema());
    builder.build(context.clone()).await?.close().await?;
    assert!(first.exists(path).await?);
    assert!(!second.exists(path).await?);

    context.file_io = second.clone();
    builder.build(context).await?.close().await?;
    assert!(second.exists(path).await?);
    Ok(())
}

#[rstest]
#[case::parquet(ParquetAppenderBuilder, DataFileFormat::Parquet)]
#[case::avro(AvroAppenderBuilder, DataFileFormat::Avro)]
#[tokio::test]
async fn typed_builders_roll_physical_appenders_without_a_registry(
    #[case] builder: impl FileAppenderBuilder<Data = RecordBatch, Schema = ArrowSchemaRef>,
    #[case] format: DataFileFormat,
    #[values(false, true)] use_key_metadata: bool,
) -> iceberg::Result<()> {
    let io = FileIO::new_with_memory();
    let schema = simple_schema();
    let paths = [
        format!("memory:///data/part-00000.{format}"),
        format!("memory:///data/part-00001.{format}"),
    ];
    let mut context = AppenderBuilderContext::new(io.clone(), "memory:///template");
    context.schema = Some(schema.clone());
    let key = SecureKey::generate(AesKeySize::Bits256);
    if use_key_metadata {
        context.key_metadata =
            Some(StandardKeyMetadata::from(key.clone()).with_aad_prefix(b"template"));
    } else {
        context.encryption_key = Some(key.clone());
        context.aad_prefix = Some(b"template".as_slice().into());
    }
    let mut appender = RollingFileAppender::from_builder(
        builder,
        context,
        DefaultLocationGenerator::with_data_location("memory:///data".into()),
        DefaultFileNameGenerator::new("part".into(), None, format),
        1,
    );
    for id in [1, 2] {
        appender
            .write(&simple_batch(&schema, vec![id], vec![None]))
            .await?;
        assert_eq!(
            (appender.current_row_num(), appender.current_written_size()),
            (0, 0)
        );
    }
    let files = appender.close().await?;
    assert_eq!(files.len(), paths.len());
    let mut keys = Vec::new();
    for (builder, path) in files.into_iter().zip(paths) {
        let file = builder.build().unwrap();
        assert_eq!(
            (file.file_path(), file.file_format(), file.record_count()),
            (path.as_str(), format, 1)
        );
        assert!(io.exists(path).await?);
        let metadata = StandardKeyMetadata::decode(file.key_metadata().unwrap())?;
        assert_eq!(metadata.encryption_key().key_size(), AesKeySize::Bits256);
        assert_ne!(metadata.encryption_key(), &key);
        assert_ne!(metadata.aad_prefix().unwrap(), b"template");
        keys.push(metadata);
    }
    assert_ne!(keys[0].encryption_key(), keys[1].encryption_key());
    assert_ne!(keys[0].aad_prefix(), keys[1].aad_prefix());
    Ok(())
}

#[rstest]
#[case::deflate("deflate")]
#[case::uncompressed("uncompressed")]
#[tokio::test]
async fn avro_rolls_at_the_encoded_size_of_sliced_batches(
    #[case] codec: &str,
) -> iceberg::Result<()> {
    let io = FileIO::new_with_memory();
    let schema = simple_schema();
    let parent = simple_batch(&schema, vec![7; 8192], vec![Some("same"); 8192]);
    let slice = parent.slice(42, 128);
    let mut context = AppenderBuilderContext::new(io.clone(), "memory:///reference.avro");
    context.schema = Some(schema);
    context
        .properties
        .insert("write.avro.compression-codec".into(), codec.into());
    let mut reference = AvroAppenderBuilder.build(context.clone()).await?;
    reference.write(&slice).await?;
    let first = reference.current_written_size();
    reference.write(&slice).await?;
    let target = reference.current_written_size();
    reference.close().await?;
    assert_eq!(
        target,
        io.new_input(&context.output_path)?.read().await?.len()
    );
    assert!(first < target && target < slice.get_array_memory_size());

    let mut rolling = RollingFileAppender::from_builder(
        AvroAppenderBuilder,
        context,
        DefaultLocationGenerator::with_data_location("memory:///data".into()),
        DefaultFileNameGenerator::new("part".into(), None, DataFileFormat::Avro),
        target,
    );
    rolling.write(&slice).await?;
    assert_eq!(rolling.current_written_size(), first);
    rolling.write(&slice).await?;
    assert_eq!(rolling.current_written_size(), 0);
    let files = rolling.close().await?;
    assert_eq!(files.len(), 1);
    let file = files.into_iter().next().unwrap().build().unwrap();
    assert_eq!(
        (file.record_count(), file.file_size_in_bytes()),
        (256, target as u64)
    );
    Ok(())
}

#[tokio::test]
async fn rolling_preserves_completed_files_when_the_next_path_exists() -> iceberg::Result<()> {
    let io = FileIO::new_with_memory();
    let format = DataFileFormat::Parquet;
    let existing = "memory:///data/part-00001.parquet";
    io.new_output(existing)?.write("existing".into()).await?;
    let schema = simple_schema();
    let mut context = AppenderBuilderContext::new(io.clone(), "memory:///template");
    context.schema = Some(schema.clone());
    let mut appender = RollingFileAppender::from_builder(
        ParquetAppenderBuilder,
        context,
        DefaultLocationGenerator::with_data_location("memory:///data".into()),
        DefaultFileNameGenerator::new("part".into(), None, format),
        1,
    );
    let batch = simple_batch(&schema, vec![1], vec![None]);
    appender.write(&batch).await?;
    let err = appender.write(&batch).await.unwrap_err();
    assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
    let files = appender.close().await?;
    assert_eq!(files.len(), 1);
    assert_eq!(
        files[0].build().unwrap().file_path(),
        "memory:///data/part-00000.parquet"
    );
    assert_eq!(io.new_input(existing)?.read().await?, "existing");
    Ok(())
}

fn content_config(
    registry: &FormatModelRegistry,
    io: &FileIO,
    format: DataFileFormat,
    directory: &str,
) -> iceberg::Result<ContentWriterConfig<RecordBatch, ArrowSchemaRef>> {
    Ok(ContentWriterConfig::new(
        registry.model(format)?,
        io.clone(),
        DefaultLocationGenerator::with_data_location(format!("memory:///{directory}")),
        DefaultFileNameGenerator::new("part".into(), None, format),
    ))
}

fn partition_key(schema: &SchemaRef, id: i32) -> iceberg::Result<PartitionKey> {
    let spec = PartitionSpec::builder(schema.clone())
        .with_spec_id(3)
        .add_partition_field("id", "id_part", Transform::Identity)?
        .build()?;
    Ok(PartitionKey::new(
        spec,
        schema.clone(),
        Struct::from_iter([Some(Literal::int(id))]),
    ))
}

#[rstest]
#[tokio::test]
async fn abort_preserves_closed_partitions_and_rolled_files(
    #[values(DataFileFormat::Parquet, DataFileFormat::Avro)] format: DataFileFormat,
) -> iceberg::Result<()> {
    let io = FileIO::new_with_memory();
    let registry = format_registry();
    let schema = simple_schema();
    let config = content_config(&registry, &io, format, "clustered")?;
    let mut writer = ClusteredWriter::new(DataWriterBuilder::new(config, schema.clone()));
    for id in [1, 2] {
        let batch = simple_batch(&schema, vec![id], vec![None]);
        writer.write(&partition_key(&schema, id)?, &batch).await?;
    }
    writer.abort().await?;
    let first = format!("memory:///clustered/id_part=1/part-00000.{format}");
    let second = format!("memory:///clustered/id_part=2/part-00001.{format}");
    assert!(io.new_output(&first)?.exists().await?);
    assert!(!io.new_output(&second)?.exists().await?);

    let config = content_config(&registry, &io, format, "rolled")?.target_file_size(1);
    let mut writer = DataWriterBuilder::new(config, schema.clone())
        .build(None)
        .await?;
    writer
        .write(&simple_batch(&schema, vec![1], vec![None]))
        .await?;
    writer.abort().await?;
    assert!(
        io.new_output(format!("memory:///rolled/part-00000.{format}"))?
            .exists()
            .await?
    );
    Ok(())
}

#[rstest]
#[tokio::test]
async fn fanout_checks_the_engine_schema_on_each_roll(
    #[values(DataFileFormat::Parquet, DataFileFormat::Avro)] format: DataFileFormat,
) -> iceberg::Result<()> {
    let schema = simple_schema();
    let config = content_config(
        &format_registry(),
        &FileIO::new_with_memory(),
        format,
        "data",
    )?
    .engine_schema(Arc::new(schema_to_arrow_schema(&schema)?))
    .target_file_size(1);
    let mut writer = FanoutWriter::new(DataWriterBuilder::new(config, schema.clone()));
    for id in [1, 2, 1] {
        let key = partition_key(&schema, id)?;
        let batch = simple_batch(&schema, vec![id], vec![None]);
        let err = writer.write(&key, &batch.project(&[0])?).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DataInvalid);
        assert!(err.message().contains("engine schema column count"));
        writer.write(&key, &batch).await?;
    }
    assert_eq!(writer.close().await?.len(), 3);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn clustered_writes_require_explicit_overwrite_for_existing_files(
    #[values(DataFileFormat::Parquet, DataFileFormat::Avro)] format: DataFileFormat,
) -> iceberg::Result<()> {
    let io = FileIO::new_with_memory();
    let registry = format_registry();
    let schema = simple_schema();
    let first_path = format!("memory:///eq/id_part=1/part-00000.{format}");
    io.new_output(&first_path)?.write("existing".into()).await?;
    let config = content_config(&registry, &io, format, "eq")?;
    let mut writer =
        ClusteredWriter::new(EqualityDeleteWriterBuilder::new(config, schema.clone(), [
            1,
        ]));
    let err = writer
        .write(
            &partition_key(&schema, 1)?,
            &simple_batch(&schema, vec![1], vec![None]),
        )
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
    assert_eq!(io.new_input(&first_path)?.read().await?, "existing");

    let config = content_config(&registry, &io, format, "eq")?
        .creation_mode(FileCreationMode::Overwrite)
        .target_file_size(1);
    let mut writer =
        ClusteredWriter::new(EqualityDeleteWriterBuilder::new(config, schema.clone(), [
            1,
        ]));
    for (index, id) in [1, 1, 2].into_iter().enumerate() {
        let path = format!("memory:///eq/id_part={id}/part-{index:05}.{format}");
        io.new_output(&path)?.write("existing".into()).await?;
        writer
            .write(
                &partition_key(&schema, id)?,
                &simple_batch(&schema, vec![id], vec![None]),
            )
            .await?;
    }
    let files = writer.close().await?;
    assert_eq!(files.len(), 3);
    for file in files {
        assert_eq!(
            io.new_input(file.file_path())?.metadata().await?.size,
            file.file_size_in_bytes()
        );
    }
    Ok(())
}

#[rstest]
#[case::reuse(usize::MAX, 2)]
#[case::roll(1, 3)]
#[tokio::test]
async fn fanout_routes_interleaved_batches_to_partition_files(
    #[values(DataFileFormat::Parquet, DataFileFormat::Avro)] format: DataFileFormat,
    #[case] target: usize,
    #[case] expected_files: usize,
) -> iceberg::Result<()> {
    let io = FileIO::new_with_memory();
    let registry = format_registry();
    let schema = simple_schema();
    let config = content_config(&registry, &io, format, "data")?
        .target_file_size(target)
        .metadata(HashMap::from([(
            "source".to_string(),
            "fanout".to_string(),
        )]));
    let builder = DataWriterBuilder::new(config, schema.clone());
    let mut writer = FanoutWriter::new(builder);
    for (id, name) in [(1, "a"), (2, "b"), (1, "c")] {
        writer
            .write(
                &partition_key(&schema, id)?,
                &simple_batch(&schema, vec![id], vec![Some(name)]),
            )
            .await?;
    }
    let mut output = writer.close().await?;
    assert_eq!(output.len(), expected_files);
    output.sort_by(|a, b| a.file_path().cmp(b.file_path()));
    let mut rows = vec![];
    for file in output {
        assert_eq!(
            read_metadata_value(&io, format, file.file_path(), "source")
                .await
                .as_deref(),
            Some("fanout")
        );
        let reader = registry
            .reader_builder::<RecordBatch, ArrowSchemaRef>(
                format,
                ReaderBuilderContext::new(io.new_input(file.file_path())?),
            )?
            .build()
            .await?;
        let batches: Vec<RecordBatch> = reader.try_collect().await?;
        let id = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .value(0);
        assert_eq!(file.partition(), partition_key(&schema, id)?.data());
        assert!(
            file.file_path()
                .starts_with(&format!("memory:///data/id_part={id}/"))
        );
        assert_eq!(file.file_format(), format);
        rows.extend(batches);
    }
    let expected = simple_batch(&schema, vec![1, 1, 2], vec![
        Some("a"),
        Some("c"),
        Some("b"),
    ]);
    assert_eq!(concat_batches(&expected.schema(), &rows)?, expected);
    Ok(())
}

#[tokio::test]
async fn fanout_equality_deletes_use_custom_path_generators() -> iceberg::Result<()> {
    #[derive(Clone)]
    struct SpecLocation;

    impl LocationGenerator for SpecLocation {
        fn generate_location(&self, key: Option<&PartitionKey>, name: &str) -> String {
            let key = key.unwrap();
            format!(
                "memory:///spec-{}/{}/{name}",
                key.spec().spec_id(),
                key.to_path()
            )
        }
    }

    #[derive(Clone)]
    struct DeleteName;

    impl FileNameGenerator for DeleteName {
        fn generate_file_name(&self) -> String {
            "deletes.parquet".into()
        }
    }

    let schema = simple_schema();
    let config = ContentWriterConfig::new(
        format_registry().model::<RecordBatch, ArrowSchemaRef>(DataFileFormat::Parquet)?,
        FileIO::new_with_memory(),
        SpecLocation,
        DeleteName,
    );
    let builder = EqualityDeleteWriterBuilder::new(config, schema.clone(), [1]);
    let mut writer = FanoutWriter::new(builder);
    for id in [1, 2, 1] {
        let key = partition_key(&schema, id)?;
        writer
            .write(&key, &simple_batch(&schema, vec![id], vec![None]))
            .await?;
    }
    let files = writer.close().await?;
    let mut actual: Vec<_> = files
        .iter()
        .map(|file| (file.file_path(), file.record_count(), file.equality_ids()))
        .collect();
    actual.sort_unstable();
    assert_eq!(actual, [
        (
            "memory:///spec-3/id_part=1/deletes.parquet",
            2,
            Some(vec![1])
        ),
        (
            "memory:///spec-3/id_part=2/deletes.parquet",
            1,
            Some(vec![1])
        ),
    ]);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn clustered_delete_writers_preserve_partition_and_delete_metadata(
    #[values(DataFileFormat::Parquet, DataFileFormat::Avro)] format: DataFileFormat,
) -> iceberg::Result<()> {
    let io = FileIO::new_with_memory();
    let registry = format_registry();
    let schema = simple_schema();
    let mut equality = ClusteredWriter::new(EqualityDeleteWriterBuilder::new(
        content_config(&registry, &io, format, "eq")?,
        schema.clone(),
        [1],
    ));
    let mut position = ClusteredWriter::new(PositionDeleteWriterBuilder::new(content_config(
        &registry, &io, format, "pos",
    )?));
    for id in [1, 2] {
        let key = partition_key(&schema, id)?;
        equality
            .write(&key, &simple_batch(&schema, vec![id], vec![None]))
            .await?;
        position
            .write(
                &key,
                &RecordBatch::try_new(position_delete_arrow_schema(), vec![
                    Arc::new(StringArray::from(vec![format!("memory:///data/{id}")])),
                    Arc::new(Int64Array::from(vec![0i64])),
                ])?,
            )
            .await?;
    }
    let eq = equality.close().await?;
    let pos = position.close().await?;
    assert_eq!((eq.len(), pos.len()), (2, 2));
    for (id, (eq, pos)) in (1..).zip(eq.iter().zip(&pos)) {
        let key = partition_key(&schema, id)?;
        assert_eq!((eq.partition(), pos.partition()), (key.data(), key.data()));
        assert_eq!(eq.equality_ids(), Some(vec![1]));
        assert_eq!(
            pos.referenced_data_file(),
            Some(format!("memory:///data/{id}"))
        );
    }
    Ok(())
}

#[rstest]
#[case::unused(0, 1, 0)]
#[case::below_target(2, usize::MAX, 1)]
#[case::roll_on_final_write(2, 1, 2)]
#[tokio::test]
async fn rolling_data_files_preserve_partition_keys_and_rows(
    #[values(DataFileFormat::Parquet, DataFileFormat::Avro)] format: DataFileFormat,
    #[case] writes: usize,
    #[case] target_bytes: usize,
    #[case] expected_files: usize,
) -> iceberg::Result<()> {
    let file_io = FileIO::new_with_memory();
    let registry = format_registry();
    let schema = simple_schema();
    let spec = PartitionSpec::builder(schema.clone())
        .with_spec_id(3)
        .add_partition_field("id", "id_part", Transform::Identity)?
        .build()?;
    let partition = Struct::from_iter([Some(Literal::int(42))]);
    let batches = [
        simple_batch(&schema, vec![42, 42], vec![Some("a"), Some("b")]),
        simple_batch(&schema, vec![42], vec![Some("c")]),
    ];

    let config = content_config(&registry, &file_io, format, "data")?
        .target_file_size(target_bytes)
        .encryption(AesKeySize::Bits128);
    let builder = DataWriterBuilder::new(config, schema.clone()).sort_order(id_sort_order(&schema));
    let key = PartitionKey::new(spec, schema.clone(), partition.clone());
    let mut writer = builder.build(Some(key)).await?;
    for batch in &batches[..writes] {
        writer.write(batch).await?;
    }
    let files = writer.close().await?;
    assert_eq!(files.len(), expected_files);
    if let [first, second] = files.as_slice() {
        assert_ne!(first.key_metadata(), second.key_metadata());
    }
    let mut actual = Vec::new();
    for (i, file) in files.iter().enumerate() {
        assert_eq!(
            file.file_path(),
            format!("memory:///data/id_part=42/part-{i:05}.{format}")
        );
        assert_eq!(
            (file.partition(), file.file_format(), file.sort_order_id()),
            (&partition, format, Some(5))
        );
        let reader = registry
            .reader_builder::<RecordBatch, ArrowSchemaRef>(
                format,
                ReaderBuilderContext::new(file_io.new_input(file.file_path())?),
            )?
            .project(schema.clone())
            .with_key_metadata(file.key_metadata().unwrap())
            .build()
            .await?;
        let rows: Vec<RecordBatch> = reader.try_collect().await?;
        assert_eq!(
            file.record_count(),
            rows.iter().map(|b| b.num_rows() as u64).sum::<u64>()
        );
        actual.extend(rows);
    }
    let arrow_schema = batches[0].schema();
    assert_eq!(
        concat_batches(&arrow_schema, &actual)?,
        concat_batches(&arrow_schema, &batches[..writes])?
    );
    Ok(())
}

#[rstest]
#[case::unused(0, 1, 0)]
#[case::below_target(2, usize::MAX, 1)]
#[case::roll_on_final_write(2, 1, 2)]
#[tokio::test]
async fn rolling_deletes_finalize_ids_and_references_per_file(
    #[values(DataFileFormat::Parquet, DataFileFormat::Avro)] format: DataFileFormat,
    #[case] writes: usize,
    #[case] target_bytes: usize,
    #[case] expected_files: usize,
) -> iceberg::Result<()> {
    let file_io = FileIO::new_with_memory();
    let registry = format_registry();
    let schema = simple_schema();
    let mut eq = EqualityDeleteWriterBuilder::new(
        content_config(&registry, &file_io, format, "eq")?.target_file_size(target_bytes),
        schema.clone(),
        [1],
    )
    .sort_order(id_sort_order(&schema))
    .build(None)
    .await?;
    let mut pos = PositionDeleteWriterBuilder::new(
        content_config(&registry, &file_io, format, "pos")?.target_file_size(target_bytes),
    )
    .build(None)
    .await?;
    let paths = ["memory:///data/a", "memory:///data/b"];
    for (i, path) in paths[..writes].iter().enumerate() {
        eq.write(&simple_batch(&schema, vec![i as i32], vec![None]))
            .await?;
        pos.write(&RecordBatch::try_new(
            position_delete_arrow_schema(),
            vec![
                Arc::new(StringArray::from(vec![*path])),
                Arc::new(Int64Array::from(vec![0i64])),
            ],
        )?)
        .await?;
    }
    let eq_files = eq.close().await?;
    let pos_files = pos.close().await?;
    assert_eq!(
        (eq_files.len(), pos_files.len()),
        (expected_files, expected_files)
    );
    for (i, (eq, pos)) in eq_files.iter().zip(&pos_files).enumerate() {
        assert_eq!(
            (eq.content_type(), eq.equality_ids(), eq.sort_order_id()),
            (DataContentType::EqualityDeletes, Some(vec![1]), Some(5))
        );
        assert_eq!(
            (pos.content_type(), pos.sort_order_id()),
            (DataContentType::PositionDeletes, None)
        );
        let equality_type =
            read_metadata_value(&file_io, format, eq.file_path(), "delete-type").await;
        let equality_ids =
            read_metadata_value(&file_io, format, eq.file_path(), "delete-field-ids").await;
        let position_type =
            read_metadata_value(&file_io, format, pos.file_path(), "delete-type").await;
        assert_eq!(
            (
                equality_type.as_deref(),
                equality_ids.as_deref(),
                position_type.as_deref()
            ),
            (Some("equality"), Some("1"), Some("position"))
        );
        assert_eq!(
            pos.referenced_data_file().as_deref(),
            (expected_files == 2).then_some(paths[i])
        );
    }
    Ok(())
}

#[rstest]
#[tokio::test]
async fn rolling_writer_keeps_buffered_rows_after_rejecting_a_batch(
    #[values(DataFileFormat::Parquet, DataFileFormat::Avro)] format: DataFileFormat,
) -> iceberg::Result<()> {
    let file_io = FileIO::new_with_memory();
    let registry = format_registry();
    let mut writer =
        PositionDeleteWriterBuilder::new(content_config(&registry, &file_io, format, "pos")?)
            .build(None)
            .await?;
    let valid = RecordBatch::try_new(position_delete_arrow_schema(), vec![
        Arc::new(StringArray::from(vec!["memory:///data/a"])),
        Arc::new(Int64Array::from(vec![0i64])),
    ])?;
    writer.write(&valid).await?;
    let invalid = simple_batch(&simple_schema(), vec![1], vec![None]);
    let err = writer.write(&invalid).await.unwrap_err();
    assert_eq!(err.kind(), ErrorKind::DataInvalid);
    let files = writer.close().await?;
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].record_count(), 1);
    Ok(())
}

#[rstest]
#[case::stored(Some(100), true)]
#[case::inherited(Some(100), false)]
#[case::pre_v3(None, true)]
#[tokio::test]
async fn registered_parquet_scan_preserves_row_lineage(
    #[case] first_row_id: Option<i64>,
    #[case] stored: bool,
) -> iceberg::Result<()> {
    use iceberg::arrow::ArrowReaderBuilder;
    use iceberg::metadata_columns::{
        RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER, RESERVED_FIELD_ID_ROW_ID,
    };
    use iceberg::scan::FileScanTask;

    let dir = TempDir::new().unwrap();
    let path = dir.path().join("lineage.parquet");
    let ids = [
        RESERVED_FIELD_ID_ROW_ID,
        RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
    ];
    let batch = if stored {
        let schema = Schema::builder()
            .with_fields(vec![
                get_metadata_field(ids[0])?.clone(),
                get_metadata_field(ids[1])?.clone(),
            ])
            .build()?;
        RecordBatch::try_new(Arc::new(schema_to_arrow_schema(&schema)?), vec![
            Arc::new(Int64Array::from(vec![Some(5), None, Some(8)])),
            Arc::new(Int64Array::from(vec![Some(50), None, Some(70)])),
        ])?
    } else {
        simple_batch(&simple_schema(), vec![1, 2, 3], vec![None; 3])
    };
    let mut writer =
        ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;

    let task = FileScanTask::builder()
        .with_file_size_in_bytes(path.metadata().unwrap().len())
        .with_start(0)
        .with_length(0)
        .with_data_file_path(path.to_str().unwrap().to_owned())
        .with_data_file_format(DataFileFormat::Parquet)
        .with_schema(simple_schema())
        .with_project_field_ids(ids.to_vec())
        .with_first_row_id(first_row_id)
        .with_data_sequence_number(Some(9))
        .with_case_sensitive(true)
        .build()?;
    let scan = |registry, task| {
        ArrowReaderBuilder::new(FileIO::new_with_fs(), iceberg::Runtime::current())
            .with_format_model_registry(registry)
            .build()
            .read(Box::pin(futures::stream::iter([Ok(task)])))
    };
    let expected: Vec<RecordBatch> = scan(FormatModelRegistry::new(), task.clone())?
        .stream()
        .try_collect()
        .await?;
    let actual: Vec<RecordBatch> = scan(format_registry(), task)?
        .stream()
        .try_collect()
        .await?;
    assert_eq!(actual, expected);
    Ok(())
}

#[tokio::test]
async fn registered_parquet_uses_scan_options_and_counts_only_fetched_bytes() -> iceberg::Result<()>
{
    use iceberg::arrow::{ArrowReaderBuilder, ArrowReaderOptions, ParquetReadOptions};
    use iceberg::expr::Bind;
    use iceberg::scan::FileScanTask;
    use parquet::file::properties::WriterProperties;

    let io = FileIO::new_with_memory();
    let path = "memory:///projection.parquet";
    let schema = simple_schema();
    let padding = "x".repeat(128 * 1024);
    let batch = simple_batch(&schema, vec![1, 3], vec![Some(&padding), None]);
    let props = WriterProperties::builder()
        .set_bloom_filter_enabled(true)
        .build();
    let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), Some(props))?;
    writer.write(&batch)?;
    let bytes = writer.into_inner()?;
    let size = bytes.len() as u64;
    io.new_output(path)?.write(bytes.into()).await?;
    let predicate = Reference::new("id")
        .equal_to(Datum::int(2))
        .bind(schema.clone(), true)?;
    let task = FileScanTask::builder()
        .with_file_size_in_bytes(size)
        .with_start(0)
        .with_length(0)
        .with_data_file_path(path.to_string())
        .with_data_file_format(DataFileFormat::Parquet)
        .with_schema(schema)
        .with_project_field_ids(vec![1])
        .with_predicate(Some(predicate))
        .with_case_sensitive(true)
        .build()?;
    let options = ArrowReaderOptions::builder()
        .with_row_group_filtering_enabled(false)
        .with_bloom_filter_enabled(true)
        .with_parquet_options(
            ParquetReadOptions::builder()
                .with_metadata_size_hint(4096)
                .with_range_coalesce_bytes(128)
                .with_range_fetch_concurrency(2)
                .with_preload_column_index(false)
                .with_preload_offset_index(false)
                .build(),
        )
        .build();
    let mut totals = Vec::new();
    for registry in [FormatModelRegistry::new(), format_registry()] {
        let result = ArrowReaderBuilder::new(io.clone(), iceberg::Runtime::current())
            .with_format_model_registry(registry)
            .with_options(options.clone())
            .build()
            .read(Box::pin(futures::stream::iter([Ok(task.clone())])))?;
        let metrics = result.metrics().clone();
        let batches: Vec<_> = result.stream().try_collect().await?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        totals.push(metrics.bytes_read());
    }
    assert_eq!(totals[0], totals[1]);
    assert!(totals[1] > 0 && totals[1] < size);
    Ok(())
}

type TrackedReads = Arc<Mutex<Vec<(String, Option<u64>)>>>;

#[derive(Clone, Debug, Default)]
struct TrackingParquetModel {
    reads: TrackedReads,
}

struct TrackingReaderBuilder(TrackedReads);

impl FileReaderBuilder for TrackingReaderBuilder {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;
    type Reader = <ParquetReaderBuilder as FileReaderBuilder>::Reader;

    async fn build(
        &self,
        context: ReaderBuilderContext<Self::Schema>,
    ) -> iceberg::Result<Self::Reader> {
        self.0.lock().unwrap().push((
            context.input_file.location().to_owned(),
            context.file_size_in_bytes,
        ));
        ParquetFormatModel::default()
            .reader_builder()
            .build(context)
            .await
    }
}

impl FormatModel for TrackingParquetModel {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;
    type ReaderBuilder = TrackingReaderBuilder;
    type AppenderBuilder = <ParquetFormatModel as FormatModel>::AppenderBuilder;

    fn format(&self) -> DataFileFormat {
        DataFileFormat::Parquet
    }

    fn reader_builder(&self) -> Self::ReaderBuilder {
        TrackingReaderBuilder(self.reads.clone())
    }

    fn appender_builder(&self) -> Self::AppenderBuilder {
        ParquetFormatModel::default().appender_builder()
    }
}

#[rstest]
#[case::native_parquet(None)]
#[case::custom_parquet(Some(TrackingParquetModel::default()))]
#[tokio::test]
async fn table_scan_reads_parquet_and_avro_data_and_delete_files_end_to_end(
    #[case] parquet_override: Option<TrackingParquetModel>,
) {
    let temp_dir = TempDir::new().unwrap();
    let warehouse = format!("file://{}", temp_dir.path().join("warehouse").display());
    let catalog = MemoryCatalogBuilder::default()
        .with_storage_factory(Arc::new(LocalFsStorageFactory))
        .load(
            "memory",
            HashMap::from([(MEMORY_CATALOG_WAREHOUSE.to_string(), warehouse)]),
        )
        .await
        .unwrap();
    let ns = NamespaceIdent::new("ns".to_string());
    catalog.create_namespace(&ns, HashMap::new()).await.unwrap();

    let schema = simple_schema();
    let table = catalog
        .create_table(
            &ns,
            TableCreation::builder()
                .name("mixed_formats".to_string())
                .schema(schema.as_ref().clone())
                .build(),
        )
        .await
        .unwrap();

    let scan_registry = catalog.format_model_registry();
    scan_registry.register(AvroFormatModel::default()).unwrap();
    if let Some(model) = &parquet_override {
        scan_registry.register(model.clone()).unwrap();
    }

    let registry = format_registry();
    let file_io = table.file_io();
    let data_dir = format!("{}/data", table.metadata().location());

    let parquet_path = format!("{data_dir}/part-0.parquet");
    let mut pq_writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            DataFileFormat::Parquet,
            AppenderBuilderContext::new(file_io.clone(), &parquet_path),
        )
        .unwrap()
        .schema(schema.clone())
        .build()
        .await
        .unwrap();
    pq_writer
        .write(&simple_batch(&schema, vec![1, 2, 3, 8], vec![
            Some("p1"),
            Some("p2"),
            Some("p3"),
            Some("p8"),
        ]))
        .await
        .unwrap();
    let pq_df = pq_writer.close().await.unwrap();

    let avro_path = format!("{data_dir}/part-1.avro");
    let mut av_writer = table
        .format_model_registry()
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            DataFileFormat::Avro,
            AppenderBuilderContext::new(file_io.clone(), &avro_path),
        )
        .unwrap()
        .schema(schema.clone())
        .build()
        .await
        .unwrap();
    av_writer
        .write(&simple_batch(&schema, vec![4, 5, 6, 7], vec![
            Some("a4"),
            Some("a5"),
            Some("a6"),
            Some("a7"),
        ]))
        .await
        .unwrap();
    let av_df = av_writer.close().await.unwrap();

    let eq_del_schema = Arc::new(
        Schema::builder()
            .with_schema_id(1)
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
            ])
            .build()
            .unwrap(),
    );
    let eq_del_path = format!("{data_dir}/eq-del.avro");
    let mut eq_writer = registry
        .equality_delete_write_builder::<RecordBatch, ArrowSchemaRef>(
            DataFileFormat::Avro,
            AppenderBuilderContext::new(file_io.clone(), &eq_del_path),
        )
        .unwrap()
        .schema(eq_del_schema.clone())
        .equality_field_ids([1])
        .build()
        .await
        .unwrap();
    let eq_arrow = Arc::new(schema_to_arrow_schema(&eq_del_schema).unwrap());
    eq_writer
        .write(
            &RecordBatch::try_new(eq_arrow, vec![Arc::new(Int32Array::from(vec![2, 5]))]).unwrap(),
        )
        .await
        .unwrap();
    let eq_df = eq_writer.close().await.unwrap();

    let pos_format = if parquet_override.is_some() {
        DataFileFormat::Parquet
    } else {
        DataFileFormat::Avro
    };
    let pos_del_path = format!("{data_dir}/pos-del.{pos_format}");
    let mut pos_writer = registry
        .position_delete_write_builder::<RecordBatch, ArrowSchemaRef>(
            pos_format,
            AppenderBuilderContext::new(file_io.clone(), &pos_del_path),
        )
        .unwrap()
        .build()
        .await
        .unwrap();
    pos_writer
        .write(
            &RecordBatch::try_new(position_delete_arrow_schema(), vec![
                Arc::new(StringArray::from(vec![
                    avro_path.as_str(),
                    parquet_path.as_str(),
                ])),
                Arc::new(Int64Array::from(vec![2i64, 3])),
            ])
            .unwrap(),
        )
        .await
        .unwrap();
    let pos_df = pos_writer.close().await.unwrap();
    let expected_reads = vec![
        (parquet_path, Some(pq_df.file_size_in_bytes())),
        (pos_del_path, Some(pos_df.file_size_in_bytes())),
    ];

    let tx = Transaction::new(&table);
    let table = tx
        .fast_append()
        .add_data_files(vec![pq_df.clone(), av_df.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    let snapshot = table.metadata().current_snapshot().unwrap().clone();
    let spec = table.metadata().default_partition_spec().as_ref().clone();
    let metadata_dir = format!("{}/metadata", table.metadata().location());

    let mut data_manifest_writer = ManifestWriterBuilder::new(
        table
            .file_io()
            .new_output(format!("{metadata_dir}/data-manifest.avro"))
            .unwrap(),
        Some(snapshot.snapshot_id()),
        schema.clone(),
        spec.clone(),
    )
    .build_v2_data();
    for df in [pq_df, av_df] {
        data_manifest_writer.add_file(df, 1).unwrap();
    }
    let data_manifest = data_manifest_writer.write_manifest_file().await.unwrap();

    let mut del_manifest_writer = ManifestWriterBuilder::new(
        table
            .file_io()
            .new_output(format!("{metadata_dir}/delete-manifest.avro"))
            .unwrap(),
        Some(snapshot.snapshot_id()),
        schema.clone(),
        spec,
    )
    .build_v2_deletes();
    for df in [eq_df, pos_df] {
        del_manifest_writer.add_file(df, 2).unwrap();
    }
    let del_manifest = del_manifest_writer.write_manifest_file().await.unwrap();

    let ml_out = table
        .file_io()
        .new_output(snapshot.manifest_list())
        .unwrap()
        .writer()
        .await
        .unwrap();
    let mut ml_writer = ManifestListWriter::v2(
        ml_out,
        snapshot.snapshot_id(),
        snapshot.parent_snapshot_id(),
        2,
    );
    ml_writer
        .add_manifests(vec![data_manifest, del_manifest].into_iter())
        .unwrap();
    ml_writer.close().await.unwrap();

    let table = catalog.load_table(table.identifier()).await.unwrap();

    let batches: Vec<RecordBatch> = table
        .scan()
        .with_filter(Reference::new("id").greater_than(Datum::int(1)))
        .build()
        .unwrap()
        .to_arrow(Default::default())
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    // Both the equality key and the position are needed only for filtering.
    let projected: Vec<RecordBatch> = table
        .scan()
        .select(["name"])
        .build()
        .unwrap()
        .to_arrow(Default::default())
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut names = Vec::new();
    for batch in &projected {
        assert_eq!(batch.num_columns(), 1);
        names.extend(
            batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .iter()
                .flatten(),
        );
    }
    names.sort_unstable();
    assert_eq!(names, ["a4", "a7", "p1", "p3"]);

    if let Some(model) = parquet_override {
        let mut reads = model.reads.lock().unwrap().clone();
        reads.sort();
        reads.dedup();
        assert_eq!(reads, expected_reads);
    }

    let mut rows: Vec<(i32, String)> = Vec::new();
    for b in batches {
        let ids = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        let names = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
        for i in 0..b.num_rows() {
            rows.push((ids.value(i), names.value(i).to_string()));
        }
    }
    rows.sort_by_key(|(id, _)| *id);

    assert_eq!(rows, vec![
        (3, "p3".to_string()),
        (4, "a4".to_string()),
        (7, "a7".to_string()),
    ]);
}

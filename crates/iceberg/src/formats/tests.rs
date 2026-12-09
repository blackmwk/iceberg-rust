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
use std::sync::Arc;

use ::parquet::arrow::ArrowWriter;
use ::parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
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
use rstest::rstest;
use tempfile::TempDir;

use super::avro::read_ocf_header_metadata;
use super::*;
use crate::arrow::schema_to_arrow_schema;
use crate::encryption::{SecureKey, StandardKeyMetadata};
use crate::expr::Reference;
use crate::io::{FileIO, InputFile, LocalFsStorageFactory, OutputFile};
use crate::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalogBuilder};
use crate::metadata_columns::{RESERVED_COL_NAME_POS, get_metadata_field};
use crate::spec::{
    DataContentType, DataFileFormat, Datum, ListType, Literal, ManifestEntry, ManifestListWriter,
    ManifestStatus, ManifestWriterBuilder, MappedField, NameMapping, NestedField, NullOrder,
    PartitionSpec, PrimitiveLiteral, PrimitiveType, Schema, SchemaRef, SortDirection, SortField,
    SortOrder, Struct, StructType, Transform, Type,
};
use crate::transaction::{ApplyTransactionAction, Transaction};
use crate::writer::base_writer::data_file_writer::DataFileWriterBuilder;
use crate::writer::base_writer::position_delete_writer::position_delete_arrow_schema;
use crate::writer::file_writer::location_generator::{
    DefaultFileNameGenerator, DefaultLocationGenerator,
};
use crate::writer::file_writer::rolling_writer::RollingFileWriterBuilder;
use crate::writer::{IcebergWriter, IcebergWriterBuilder};
use crate::{Catalog, CatalogBuilder, ErrorKind, NamespaceIdent, TableCreation};

#[derive(Clone, Debug, PartialEq, Eq)]
struct CustomRow(i64);

#[derive(Clone, Debug)]
struct CustomEngineSchema;

#[derive(Debug)]
struct CustomFormatModel;

struct CustomReadBuilder {
    input_file: InputFile,
}

#[async_trait::async_trait]
impl FormatReadBuilder<CustomRow, CustomEngineSchema> for CustomReadBuilder {
    fn split(&mut self, _start: u64, _length: u64) {}
    fn project(&mut self, _schema: SchemaRef) {}
    fn engine_projection(&mut self, _schema: CustomEngineSchema) {}
    fn id_to_constant(&mut self, _constants: HashMap<i32, Literal>) {}
    fn name_mapping(&mut self, _name_mapping: Arc<NameMapping>) {}
    fn key_metadata(&mut self, _key_metadata: Vec<u8>) {}

    async fn build(self: Box<Self>) -> crate::Result<BoxBatchStream<CustomRow>> {
        let bytes = self.input_file.read().await?;
        let text = std::str::from_utf8(&bytes).unwrap();
        let rows: Vec<crate::Result<CustomRow>> = text
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| Ok(CustomRow(l.parse::<i64>().unwrap())))
            .collect();
        Ok(Box::pin(futures::stream::iter(rows)))
    }
}

struct CustomWriteBuilder {
    output_file: OutputFile,
}

struct CustomAppender {
    output_file: OutputFile,
    rows: Vec<i64>,
}

#[async_trait::async_trait]
impl FileAppender<CustomRow> for CustomAppender {
    async fn write(&mut self, data: &CustomRow) -> crate::Result<()> {
        self.rows.push(data.0);
        Ok(())
    }

    fn current_row_num(&self) -> usize {
        self.rows.len()
    }

    fn current_written_size(&self) -> usize {
        self.rows.len() * 8
    }

    async fn close(self: Box<Self>) -> crate::Result<crate::spec::DataFileBuilder> {
        let payload = self
            .rows
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        let len = payload.len() as u64;
        let location = self.output_file.location().to_string();
        self.output_file.write(payload.into()).await?;
        let mut b = crate::spec::DataFileBuilder::default();
        b.content(DataContentType::Data)
            .file_path(location)
            .file_format(DataFileFormat::Orc)
            .partition(Struct::empty())
            .record_count(self.rows.len() as u64)
            .file_size_in_bytes(len);
        Ok(b)
    }
}

#[async_trait::async_trait]
impl FormatWriteBuilder<CustomRow, CustomEngineSchema> for CustomWriteBuilder {
    fn schema(&mut self, _schema: SchemaRef) {}
    fn engine_schema(&mut self, _schema: CustomEngineSchema) {}
    fn content(&mut self, _content: DataContentType) {}
    fn overwrite(&mut self) {}
    fn key_metadata(&mut self, _key_metadata: StandardKeyMetadata) {}
    fn file_encryption_key(&mut self, _encryption_key: SecureKey) {}
    fn aad_prefix(&mut self, _aad_prefix: Box<[u8]>) {}

    async fn build(self: Box<Self>) -> crate::Result<Box<dyn FileAppender<CustomRow>>> {
        Ok(Box::new(CustomAppender {
            output_file: self.output_file,
            rows: Vec::new(),
        }))
    }
}

impl FormatModel<CustomRow, CustomEngineSchema> for CustomFormatModel {
    fn format(&self) -> DataFileFormat {
        DataFileFormat::Orc
    }

    fn read_builder(&self, input_file: InputFile) -> ReadBuilder<CustomRow, CustomEngineSchema> {
        ReadBuilder::new(Box::new(CustomReadBuilder { input_file }))
    }

    fn write_builder(
        &self,
        output_file: OutputFile,
    ) -> ModelWriteBuilder<CustomRow, CustomEngineSchema> {
        ModelWriteBuilder::new(Box::new(CustomWriteBuilder { output_file }))
    }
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
        DataFileFormat::Avro => read_ocf_header_metadata(&bytes, key).unwrap(),
        other => panic!("unexpected format {other}"),
    }
}

#[tokio::test]
async fn registry_registers_custom_non_arrow_model_and_isolates_instances() {
    let isolated = FormatModelRegistry::new();
    assert!(
        isolated
            .model::<RecordBatch, ArrowSchemaRef>(DataFileFormat::Parquet)
            .is_err()
    );

    isolated.register(Arc::new(CustomFormatModel)).unwrap();
    assert!(
        FormatModelRegistry::default_registry()
            .model::<CustomRow, CustomEngineSchema>(DataFileFormat::Orc)
            .is_err()
    );

    let file_io = FileIO::new_with_memory();
    let path = "memory:///custom/data.orc";
    let mut writer = isolated
        .data_write_builder::<CustomRow, CustomEngineSchema>(
            DataFileFormat::Orc,
            file_io.new_output(path).unwrap(),
        )
        .unwrap()
        .schema(simple_schema())
        .engine_schema(CustomEngineSchema)
        .build()
        .await
        .unwrap();
    writer.write(&CustomRow(10)).await.unwrap();
    writer.write(&CustomRow(25)).await.unwrap();
    let df = writer.close().await.unwrap();
    assert_eq!(df.file_format(), DataFileFormat::Orc);
    assert_eq!(df.record_count(), 2);

    let rows: Vec<CustomRow> = isolated
        .read_builder::<CustomRow, CustomEngineSchema>(
            DataFileFormat::Orc,
            file_io.new_input(path).unwrap(),
        )
        .unwrap()
        .project(simple_schema())
        .engine_projection(CustomEngineSchema)
        .build()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(rows, vec![CustomRow(10), CustomRow(25)]);
}

#[test]
fn registry_rejects_duplicate_registration_and_schema_type_mismatch() {
    let registry = FormatModelRegistry::new();
    registry
        .register(Arc::new(ParquetFormatModel::new()))
        .unwrap();

    let dup_err = registry
        .register(Arc::new(ParquetFormatModel::new()))
        .unwrap_err();
    assert_eq!(dup_err.kind(), ErrorKind::DataInvalid);

    let schema_mismatch = registry
        .model::<RecordBatch, ()>(DataFileFormat::Parquet)
        .unwrap_err();
    assert_eq!(schema_mismatch.kind(), ErrorKind::DataInvalid);

    let missing_format = registry
        .model::<RecordBatch, ArrowSchemaRef>(DataFileFormat::Orc)
        .unwrap_err();
    assert_eq!(missing_format.kind(), ErrorKind::FeatureUnsupported);
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn data_writer_and_read_builder_roundtrip_primitives_and_nested_types(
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
                    Type::Map(crate::spec::MapType::new(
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
                    Type::Map(crate::spec::MapType::new(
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
    let registry = FormatModelRegistry::default_registry();

    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            file_io.new_output(&path).unwrap(),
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
        .read_builder::<RecordBatch, ArrowSchemaRef>(format, file_io.new_input(&path).unwrap())
        .unwrap()
        .project(schema.clone())
        .build()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let actual = concat_batches(&arrow_schema, &batches).unwrap();
    let expected = arrow_utils::coerce_batch_to_arrow_schema(&input_batch, &arrow_schema, None)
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
    let registry = FormatModelRegistry::default_registry();

    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            file_io.new_output(&path).unwrap(),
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
    let batches: Vec<RecordBatch> = registry
        .read_builder::<RecordBatch, ArrowSchemaRef>(format, file_io.new_input(&path).unwrap())
        .unwrap()
        .project(schema)
        .engine_projection(read_engine_schema.clone())
        .build()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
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
    let registry = FormatModelRegistry::default_registry();

    let writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            file_io.new_output(&path).unwrap(),
        )
        .unwrap()
        .schema(schema.clone())
        .build()
        .await
        .unwrap();
    let df = writer.close().await.unwrap();
    assert_eq!(df.record_count(), 0);
    assert!(df.file_size_in_bytes() > 0);

    let batches: Vec<RecordBatch> = registry
        .read_builder::<RecordBatch, ArrowSchemaRef>(format, file_io.new_input(&path).unwrap())
        .unwrap()
        .project(schema)
        .build()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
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
    let registry = FormatModelRegistry::default_registry();

    let no_schema_err = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            file_io.new_output("memory:///err/no_schema").unwrap(),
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
            file_io.new_output("memory:///err/missing_part").unwrap(),
        )
        .unwrap()
        .schema(schema.clone())
        .spec(part_spec.clone())
        .build()
        .await
        .unwrap_err();
    assert_eq!(missing_part_err.kind(), ErrorKind::DataInvalid);

    let sort_order = SortOrder::builder()
        .with_order_id(5)
        .with_sort_field(
            SortField::builder()
                .source_id(1)
                .transform(Transform::Identity)
                .direction(SortDirection::Ascending)
                .null_order(NullOrder::First)
                .build(),
        )
        .build(&schema)
        .unwrap();

    let path = format!("memory:///ok/part.{format}");
    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            file_io.new_output(&path).unwrap(),
        )
        .unwrap()
        .schema(schema.clone())
        .spec(part_spec)
        .partition(Struct::from_iter([Some(Literal::int(42))]))
        .sort_order(sort_order)
        .build()
        .await
        .unwrap();
    writer
        .write(&simple_batch(&schema, vec![42], vec![Some("x")]))
        .await
        .unwrap();
    let df = writer.close().await.unwrap();
    assert_eq!(df.partition_spec_id, 3);
    assert_eq!(df.partition(), &Struct::from_iter([Some(Literal::int(42))]));
    assert_eq!(df.sort_order_id(), Some(5));
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn read_builder_projects_evolves_types_and_injects_constants(#[case] format: DataFileFormat) {
    let write_schema = simple_schema();
    let file_io = FileIO::new_with_memory();
    let path = format!("memory:///evolve/data.{format}");
    let registry = FormatModelRegistry::default_registry();

    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            file_io.new_output(&path).unwrap(),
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

    let pos_field = get_metadata_field(crate::metadata_columns::RESERVED_FIELD_ID_POS)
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

    let batches: Vec<RecordBatch> = registry
        .read_builder::<RecordBatch, ArrowSchemaRef>(format, file_io.new_input(&path).unwrap())
        .unwrap()
        .project(read_schema.clone())
        .id_to_constant(HashMap::from([(
            5,
            Literal::Primitive(PrimitiveLiteral::String("US".to_string())),
        )]))
        .build()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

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
    let registry = FormatModelRegistry::default_registry();

    for bad_ids in [vec![], vec![1, 1], vec![99], vec![2]] {
        let err = registry
            .equality_delete_write_builder::<RecordBatch, ArrowSchemaRef>(
                format,
                file_io.new_output("memory:///eq/bad").unwrap(),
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
            file_io.new_output(&path).unwrap(),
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
    let registry = FormatModelRegistry::default_registry();
    let single_path = format!("memory:///pos/single.{format}");

    let mut single_writer = registry
        .position_delete_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            file_io.new_output(&single_path).unwrap(),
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
            file_io.new_output(&multi_path).unwrap(),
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
    let registry = FormatModelRegistry::default_registry();

    let mut w1 = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            file_io.new_output(&path).unwrap(),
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
            file_io.new_output(&path).unwrap(),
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
            file_io.new_output(&path).unwrap(),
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
        .read_builder::<RecordBatch, ArrowSchemaRef>(format, file_io.new_input(&path).unwrap())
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
    let registry = FormatModelRegistry::default_registry();

    let bad_err = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            file_io.new_output(&path).unwrap(),
        )
        .unwrap()
        .schema(schema.clone())
        .set(codec_key, "not_a_codec")
        .build()
        .await
        .unwrap_err();
    assert_eq!(bad_err.kind(), ErrorKind::DataInvalid);

    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            file_io.new_output(&path).unwrap(),
        )
        .unwrap()
        .schema(schema.clone())
        .set(codec_key, codec_val)
        .set("unknown.custom.property", "ignored")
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
    let registry = FormatModelRegistry::default_registry();

    let path_km = format!("memory:///enc/km.{format}");
    let km = StandardKeyMetadata::try_new(b"0123456789abcdef")
        .unwrap()
        .with_aad_prefix(b"aad-prefix-12345");
    let mut w1 = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            file_io.new_output(&path_km).unwrap(),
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
        .read_builder::<RecordBatch, ArrowSchemaRef>(format, file_io.new_input(&path_km).unwrap())
        .unwrap()
        .project(schema.clone())
        .build()
        .await;
    assert!(plain_attempt.is_err());

    let decrypted1: Vec<RecordBatch> = registry
        .read_builder::<RecordBatch, ArrowSchemaRef>(format, file_io.new_input(&path_km).unwrap())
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
            file_io.new_output(&path_raw).unwrap(),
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
        .read_builder::<RecordBatch, ArrowSchemaRef>(format, file_io.new_input(&path_raw).unwrap())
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
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn read_builder_split_reads_partition_file_without_duplicates_or_gaps(
    #[case] format: DataFileFormat,
) {
    let schema = simple_schema();
    let file_io = FileIO::new_with_memory();
    let path = format!("memory:///splits/data.{format}");
    let registry = FormatModelRegistry::default_registry();

    let mut writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            format,
            file_io.new_output(&path).unwrap(),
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
    let total_len = df.file_size_in_bytes();

    let pos_field = get_metadata_field(crate::metadata_columns::RESERVED_FIELD_ID_POS)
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

    let step = (total_len / 4).max(1);
    let mut collected_ids = Vec::new();
    let mut collected_pos = Vec::new();
    let mut start = 0u64;
    while start < total_len {
        let len = (total_len - start).min(step);
        let batches: Vec<RecordBatch> = registry
            .read_builder::<RecordBatch, ArrowSchemaRef>(format, file_io.new_input(&path).unwrap())
            .unwrap()
            .project(read_schema.clone())
            .split(start, len)
            .batch_size(7)
            .build()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        for b in batches {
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
        start += len;
    }

    let expected_ids: Vec<i32> = (0..100).collect();
    let expected_pos: Vec<i64> = (0..100).collect();
    assert_eq!(collected_ids, expected_ids);
    assert_eq!(collected_pos, expected_pos);
}

#[rstest]
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn read_builder_resolves_files_without_field_ids_via_name_mapping_and_fallback(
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

    let registry = FormatModelRegistry::default_registry();
    let mapped_batches: Vec<RecordBatch> = registry
        .read_builder::<RecordBatch, ArrowSchemaRef>(format, file_io.new_input(&path).unwrap())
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
        .read_builder::<RecordBatch, ArrowSchemaRef>(format, file_io.new_input(&path).unwrap())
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
#[case::parquet(DataFileFormat::Parquet)]
#[case::avro(DataFileFormat::Avro)]
#[tokio::test]
async fn format_file_writer_builder_integrates_with_rolling_data_file_writer(
    #[case] format: DataFileFormat,
) {
    let temp_dir = TempDir::new().unwrap();
    let file_io = FileIO::new_with_fs();
    let schema = simple_schema();
    let location_gen =
        DefaultLocationGenerator::with_data_location(temp_dir.path().to_str().unwrap().to_string());
    let file_name_gen = DefaultFileNameGenerator::new("roll".to_string(), None, format);

    let format_builder = FormatFileWriterBuilder::new(format, schema.clone());
    let rolling_builder = RollingFileWriterBuilder::new(
        format_builder,
        256,
        file_io.clone(),
        location_gen,
        file_name_gen,
    );
    let mut data_writer = DataFileWriterBuilder::new(rolling_builder)
        .build(None)
        .await
        .unwrap();

    for i in 0..4 {
        let ids: Vec<i32> = (i * 25..(i + 1) * 25).collect();
        let names: Vec<String> = ids.iter().map(|v| format!("payload-{v:04}")).collect();
        let refs: Vec<Option<&str>> = names.iter().map(|s| Some(s.as_str())).collect();
        data_writer
            .write(simple_batch(&schema, ids, refs))
            .await
            .unwrap();
    }
    let data_files = data_writer.close().await.unwrap();
    assert!(data_files.len() >= 2);
    assert!(data_files.iter().all(|df| df.file_format() == format));
    let total_rows: u64 = data_files.iter().map(|df| df.record_count()).sum();
    assert_eq!(total_rows, 100);
}

#[tokio::test]
async fn table_scan_reads_parquet_and_avro_data_and_delete_files_end_to_end() {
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

    let registry = table.format_model_registry();
    let file_io = table.file_io();
    let data_dir = format!("{}/data", table.metadata().location());

    let parquet_path = format!("{data_dir}/part-0.parquet");
    let mut pq_writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            DataFileFormat::Parquet,
            file_io.new_output(&parquet_path).unwrap(),
        )
        .unwrap()
        .schema(schema.clone())
        .build()
        .await
        .unwrap();
    pq_writer
        .write(&simple_batch(&schema, vec![1, 2, 3], vec![
            Some("p1"),
            Some("p2"),
            Some("p3"),
        ]))
        .await
        .unwrap();
    let pq_df = pq_writer.close().await.unwrap();

    let avro_path = format!("{data_dir}/part-1.avro");
    let mut av_writer = registry
        .data_write_builder::<RecordBatch, ArrowSchemaRef>(
            DataFileFormat::Avro,
            file_io.new_output(&avro_path).unwrap(),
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
            file_io.new_output(&eq_del_path).unwrap(),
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

    let pos_del_path = format!("{data_dir}/pos-del.avro");
    let mut pos_writer = registry
        .position_delete_write_builder::<RecordBatch, ArrowSchemaRef>(
            DataFileFormat::Avro,
            file_io.new_output(&pos_del_path).unwrap(),
        )
        .unwrap()
        .build()
        .await
        .unwrap();
    pos_writer
        .write(
            &RecordBatch::try_new(position_delete_arrow_schema(), vec![
                Arc::new(StringArray::from(vec![avro_path.as_str()])),
                Arc::new(Int64Array::from(vec![2i64])),
            ])
            .unwrap(),
        )
        .await
        .unwrap();
    let pos_df = pos_writer.close().await.unwrap();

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
        data_manifest_writer
            .add_entry(
                ManifestEntry::builder()
                    .status(ManifestStatus::Added)
                    .snapshot_id(snapshot.snapshot_id())
                    .sequence_number(1)
                    .file_sequence_number(1)
                    .data_file(df)
                    .build(),
            )
            .unwrap();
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
        del_manifest_writer
            .add_entry(
                ManifestEntry::builder()
                    .status(ManifestStatus::Added)
                    .snapshot_id(snapshot.snapshot_id())
                    .sequence_number(2)
                    .file_sequence_number(2)
                    .data_file(df)
                    .build(),
            )
            .unwrap();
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

    let table = crate::table::Table::builder()
        .file_io(table.file_io().clone())
        .metadata(table.metadata_ref())
        .identifier(table.identifier().clone())
        .runtime(crate::Runtime::try_current().unwrap())
        .disable_cache()
        .build()
        .unwrap();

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

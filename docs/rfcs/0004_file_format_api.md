<!--
  Licensed to the Apache Software Foundation (ASF) under one
  or more contributor license agreements.  See the NOTICE file
  distributed with this work for additional information
  regarding copyright ownership.  The ASF licenses this file
  to you under the Apache License, Version 2.0 (the
  "License"); you may not use this file except in compliance
  with the License.  You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

  Unless required by applicable law or agreed to in writing,
  software distributed under the License is distributed on an
  "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  KIND, either express or implied.  See the License for the
  specific language governing permissions and limitations
  under the License.
-->

# RFC: File Format API

**Status:** Draft  
**Target:** Apache Iceberg Rust (`iceberg-rust`)

## 1. Motivation and Scope

### 1.1 Problem Statement

The Iceberg specification supports multiple data and delete file formats (`parquet`,
`avro`, `orc`), and new columnar formats such as Vortex and Lance are actively
integrating with the Iceberg ecosystem. In `iceberg-rust` today, however, format
handling is tightly coupled to Parquet:

1. **Hard-wired read pipeline.** `TableScan::to_arrow` delegates to `ArrowReader`,
   whose `FileScanTaskReader` unconditionally opens every `FileScanTask` with
   `ParquetRecordBatchStreamBuilder`, ignoring `FileScanTask::data_file_format()`.
   Likewise, `BasicDeleteFileLoader` reads every delete file through Parquet, so
   tables containing Avro data or delete files cannot be scanned.
2. **No format registry or unified read/write builder contract.** On the write
   side, `writer::file_writer::FileWriterBuilder` is static-generic over Arrow
   `RecordBatch` and implemented only by `ParquetWriterBuilder`. There is no
   dynamic dispatch boundary for selecting a format at runtime from table
   properties (`write.format.default`, `write.delete.format.default`) or manifest
   entries, and no unified builder API for passing format properties, file-level
   metadata, overwrite flags, or encryption keys across formats.
3. **Closed in-memory representation.** Tying the lowest-level format boundary
   exclusively to `arrow_array::RecordBatch` prevents engines with non-Arrow
   internal row or batch representations (or engines pinned to a different Arrow
   major version) from plugging into Iceberg file readers and writers without an
   extra materialization step.

Apache Iceberg Java addressed the analogous problem in Iceberg 1.11.0 via the File
Format API (`org.apache.iceberg.formats`: `FormatModel<D, S>`,
`FormatModelRegistry`, `ReadBuilder<D, S>`, `ModelWriteBuilder<D, S>`, and
`FileWriterBuilder`). This RFC adapts that architecture to idiomatic, async Rust.

### 1.2 Scope

This RFC defines:

- The `iceberg::formats` module: `FormatModel<D, S>`, `FormatModelRegistry`,
  `ReadBuilder<D, S>` (`FormatReadBuilder<D, S>`), `ModelWriteBuilder<D, S>`
  (`FormatWriteBuilder<D, S>`), `FileAppender<D>`, content-specific writer
  builders (`DataWriteBuilder`, `EqualityDeleteWriteBuilder`,
  `PositionDeleteWriteBuilder`), and `FormatFileWriterBuilder` bridging into
  `RollingFileWriterBuilder`.
- Built-in Arrow (`RecordBatch`, `arrow_schema::SchemaRef`) implementations for
  both **Parquet** (`ParquetFormatModel`) and **Avro** (`AvroFormatModel`).
- Format-dispatched reading in `ArrowReader` (`TableScan::to_arrow`) and
  `BasicDeleteFileLoader`, plus optional `FormatModelRegistry` injection on
  `TableBuilder` and `ArrowReaderBuilder`.
- Format-agnostic encryption configuration covering both native Parquet Modular
  Encryption (PME) and Avro AES-GCM Stream (AGS1) encryption.

### 1.3 Non-Goals

- **ORC, Vortex, and Lance implementations.** External or follow-up crates can
  implement `FormatModel` and register with `FormatModelRegistry` without changes
  to core orchestration.
- **Puffin files.** Puffin stores table statistics and V3 deletion vectors rather
  than tabular records and continues to use `iceberg::puffin`, matching Java.
- **Runtime shared-library loading (`dlopen`).** Format composition happens via
  Rust crates and explicit registration into `FormatModelRegistry`.
- **Variant shredding inference.** `engine_schema` and writer property hooks are
  included on the builders; automatic variant shredding analysis is deferred.

---

## 2. High-Level Architecture

The File Format API separates **storage format** (`DataFileFormat`: Parquet, Avro,
ORC, ...) from **in-memory data representation** (`D`, with engine schema `S`).
`FormatModelRegistry` indexes models by `(DataFileFormat, TypeId::of::<D>())` and
verifies `TypeId::of::<S>()` on lookup, providing type-safe dynamic dispatch at
file boundaries without `unsafe` code.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│        TableScan / ArrowReader / DeleteFileLoader / RollingFileWriter       │
│                         or Direct Engine Integration                        │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                             FormatModelRegistry                             │
│   Key: (DataFileFormat, TypeId /* D */) -> Arc<dyn FormatModel<D, S>>       │
│   - Scoped instances (FormatModelRegistry::new / with_builtin)              │
│   - Process-wide default (FormatModelRegistry::default_registry)            │
└──────────────────┬───────────────────────────────────────┬──────────────────┘
                   │ read_builder                          │ data_write_builder
                   │                                       │ equality_delete_write_builder
                   ▼                                       │ position_delete_write_builder
┌──────────────────────────────────┐                       ▼
│         ReadBuilder<D, S>        │     ┌────────────────────────────────────┐
│  Wraps Box<dyn FormatReadBuilder>│     │  DataWriteBuilder<D, S>            │
│  - split(start, length)          │     │  EqualityDeleteWriteBuilder<D, S>  │
│  - project(SchemaRef)            │     │  PositionDeleteWriteBuilder<D, S>  │
│  - engine_projection(S)          │     └─────────────────┬──────────────────┘
│  - filter(BoundPredicate)        │                       │ delegates physical config
│  - case_sensitive(bool)          │                       ▼
│  - batch_size(usize)             │     ┌────────────────────────────────────┐
│  - id_to_constant(...)           │     │       ModelWriteBuilder<D, S>      │
│  - with_name_mapping(...)        │     │ Wraps Box<dyn FormatWriteBuilder>  │
│  - with_key_metadata(...)        │     │ - schema / engine_schema / content │
│  - set / set_all                 │     │ - set / meta / overwrite           │
└──────────────────┬───────────────┘     │ - key_metadata / encryption key    │
                   │ build().await       └─────────────────┬──────────────────┘
                   ▼                                       │ build().await
        BoxBatchStream<D>                                  ▼
   (BoxStream<'static, Result<D>>)              Box<dyn FileAppender<D>>
                                                           │ close().await
                                                           ▼
                                                DataFileBuilder -> DataFile
```

Built-in models registered in `FormatModelRegistry::with_builtin()`:

| Format | `D` | `S` | Implementation |
| --- | --- | --- | --- |
| `DataFileFormat::Parquet` | `arrow_array::RecordBatch` | `arrow_schema::SchemaRef` | `ParquetFormatModel` |
| `DataFileFormat::Avro` | `arrow_array::RecordBatch` | `arrow_schema::SchemaRef` | `AvroFormatModel` |

Engines with custom row or batch types implement `FormatModel<CustomBatch, CustomSchema>`
and register them into a `FormatModelRegistry` without intermediate Arrow conversion.

---

## 3. Core Traits and Types (`iceberg::formats`)

### 3.1 Module Layout

```
crates/iceberg/src/formats/
├── mod.rs          # Public exports and BoxBatchStream<D>
├── model.rs        # FormatModel<D, S>
├── read.rs         # FormatReadBuilder<D, S> trait and ReadBuilder<D, S> struct
├── write.rs        # FileAppender<D>, FormatWriteBuilder<D, S>, ModelWriteBuilder<D, S>,
│                   # DataWriter, EqualityDeleteWriter, PositionDeleteWriter,
│                   # and FormatFileWriterBuilder
├── registry.rs     # FormatModelRegistry
├── parquet/
│   └── mod.rs      # ParquetFormatModel
└── avro/
    └── mod.rs      # AvroFormatModel
```

### 3.2 `FormatModel<D, S>`

```rust
pub trait FormatModel<D, S = ()>: Debug + Send + Sync + 'static
where
    D: Send + 'static,
    S: Send + Sync + 'static,
{
    /// Physical file format handled by this model.
    fn format(&self) -> DataFileFormat;

    /// Creates a reader builder for `input_file`.
    fn read_builder(&self, input_file: InputFile) -> ReadBuilder<D, S>;

    /// Creates a physical writer builder for `output_file`.
    fn write_builder(&self, output_file: OutputFile) -> ModelWriteBuilder<D, S>;
}
```

Unlike Java's `FormatModel<D, S>`, `type()` and `schemaType()` class tokens are
unnecessary on the trait: Rust's `TypeId::of::<D>()` and `TypeId::of::<S>()`
identify both types at registration and lookup time without runtime reflection or
unchecked casts.

### 3.3 Separating Builder Wrapper Structs from Implementor Traits

Directly exposing `Box<dyn ReadBuilderTrait<D, S>>` to callers has two drawbacks in
Rust:

1. Generic convenience methods such as `set(impl Into<String>, impl Into<String>)`
   and `set_all(impl IntoIterator<...>)` are not dyn-compatible.
2. Consuming receiver methods (`self: Box<Self> -> Box<dyn Trait>`) cannot provide
   default trait implementations without requiring `Self: Sized`, which would make
   adding new optional builder settings in minor releases a breaking change for
   external `FormatModel` implementors.

To avoid both issues, each builder is split into:

- A dyn-compatible implementor trait (`FormatReadBuilder<D, S>`,
  `FormatWriteBuilder<D, S>`) using `&mut self` configuration methods (allowing
  non-breaking default methods in future releases) and `self: Box<Self>` only on
  `async fn build`.
- A concrete, consuming fluent struct (`ReadBuilder<D, S>`,
  `ModelWriteBuilder<D, S>`) wrapping `Box<dyn Format...Builder<D, S>>` for
  ergonomic caller chaining.

### 3.4 Read Path: `FormatReadBuilder<D, S>` and `ReadBuilder<D, S>`

```rust
pub type BoxBatchStream<D> = BoxStream<'static, Result<D>>;

#[async_trait]
pub trait FormatReadBuilder<D, S = ()>: Send
where
    D: Send + 'static,
    S: Send + Sync + 'static,
{
    /// Restricts the read to the byte range `[start, start + length)`.
    fn split(&mut self, start: u64, length: u64);

    /// Sets the projected Iceberg schema.
    fn project(&mut self, schema: SchemaRef);

    /// Sets the engine's projected schema representation.
    fn engine_projection(&mut self, schema: S);

    /// Sets whether column matching and pushed-down filters are case-sensitive.
    /// Defaults to `true`.
    fn case_sensitive(&mut self, _case_sensitive: bool) {}

    /// Pushes down a bound filter predicate on a best-effort basis.
    /// Readers may return unfiltered or partially filtered batches; callers that
    /// require exact filtering must evaluate residual predicates.
    fn filter(&mut self, _predicate: BoundPredicate) {}

    /// Sets a format-specific reader property. Unknown keys are ignored.
    fn set(&mut self, _key: String, _value: String) {}

    /// Sets the target number of records per output batch.
    fn batch_size(&mut self, _batch_size: usize) {}

    /// Supplies metadata-derived constant values keyed by Iceberg field ID.
    fn id_to_constant(&mut self, constants: HashMap<i32, Literal>);

    /// Sets the external-to-Iceberg field ID mapping for files lacking field IDs.
    fn name_mapping(&mut self, name_mapping: Arc<NameMapping>);

    /// Sets encoded `StandardKeyMetadata` for decrypting an encrypted file.
    fn key_metadata(&mut self, key_metadata: Vec<u8>);

    /// Opens the file and builds the output batch stream.
    async fn build(self: Box<Self>) -> Result<BoxBatchStream<D>>;
}
```

`ReadBuilder<D, S>` wraps `Box<dyn FormatReadBuilder<D, S>>` and exposes consuming
fluent methods (`split`, `project`, `engine_projection`, `case_sensitive`,
`filter`, `set`, `set_all`, `batch_size`, `id_to_constant`, `with_constant`,
`with_name_mapping`, `with_key_metadata`, and `async fn build(self)`).

### 3.5 Write Path: `FileAppender<D>`, `FormatWriteBuilder<D, S>`, and `ModelWriteBuilder<D, S>`

`FileAppender<D>` is the format-level single-file writer analogous to Java's
`org.apache.iceberg.io.FileAppender<D>`:

```rust
#[async_trait]
pub trait FileAppender<D: Send + 'static>: Send + 'static {
    /// Appends a batch or record to the open file.
    async fn write(&mut self, data: &D) -> Result<()>;

    /// Number of rows written to this file so far.
    fn current_row_num(&self) -> usize;

    /// Bytes buffered or flushed for this file so far, used for rollover checks.
    fn current_written_size(&self) -> usize;

    /// Flushes and closes the file, returning physical metadata and metrics.
    async fn close(self: Box<Self>) -> Result<DataFileBuilder>;
}
```

Consuming `self: Box<Self>` in `close` enforces single-close semantics at compile
time rather than through runtime state checks.

```rust
#[async_trait]
pub trait FormatWriteBuilder<D, S = ()>: Send
where
    D: Send + 'static,
    S: Send + Sync + 'static,
{
    /// Sets the Iceberg schema of the file to write.
    fn schema(&mut self, schema: SchemaRef);

    /// Sets the engine-specific input schema representation.
    fn engine_schema(&mut self, schema: S);

    /// Sets the target content type (`Data`, `EqualityDeletes`, `PositionDeletes`).
    fn content(&mut self, content: DataContentType);

    /// Sets a writer configuration property. Unknown keys are ignored.
    fn set(&mut self, _key: String, _value: String) {}

    /// Sets a key-value entry in the created file's metadata header/footer.
    fn meta(&mut self, _key: String, _value: String) {}

    /// Allows overwriting `output_file` if it already exists. Disabled by default.
    fn overwrite(&mut self);

    /// Sets `StandardKeyMetadata` for encrypting the output file.
    fn key_metadata(&mut self, key_metadata: StandardKeyMetadata);

    /// Sets the raw Data Encryption Key (`SecureKey`) for encrypting the file.
    fn file_encryption_key(&mut self, encryption_key: SecureKey);

    /// Sets the AAD prefix used with `file_encryption_key`.
    fn aad_prefix(&mut self, aad_prefix: Box<[u8]>);

    /// Validates configuration and opens the `FileAppender`.
    async fn build(self: Box<Self>) -> Result<Box<dyn FileAppender<D>>>;
}
```

### 3.6 Content Writers: `DataWriter`, `EqualityDeleteWriter`, `PositionDeleteWriter`

On top of `ModelWriteBuilder<D, S>`, `FormatModelRegistry` provides three typed
content writer builders corresponding to Java's
`FormatModelRegistry.{dataWriteBuilder, equalityDeleteWriteBuilder, positionDeleteWriteBuilder}`:

1. **`DataWriteBuilder<D, S>` -> `DataWriter<D>`**
   - Configures `DataContentType::Data`, requires `schema`, validates `spec` and
     `partition` compatibility (requiring a partition `Struct` when `spec` is
     partitioned), optionally records `sort_order_id`, and finalizes `DataFile` on
     `close(self) -> Result<DataFile>`.
2. **`EqualityDeleteWriteBuilder<D, S>` -> `EqualityDeleteWriter<D>`**
   - Configures `DataContentType::EqualityDeletes`, requires `schema` and
     non-empty, non-duplicate `equality_field_ids` present in `schema`, writes
     `"delete-type" = "equality"` and `"delete-field-ids"` into file metadata, and
     finalizes `DataFile` with `equality_ids` on `close(self) -> Result<DataFile>`.
3. **`PositionDeleteWriteBuilder<D, S>` -> `PositionDeleteWriter<D>`**
   - Configures `DataContentType::PositionDeletes` with the canonical
     `position_delete_schema()` (`file_path`: field ID `2147483546`, `pos`: field
     ID `2147483545`) and `"delete-type" = "position"`.
   - Does not expose `schema()`, `equality_field_ids()`, or `sort_order()` methods,
     turning Java's runtime `UnsupportedOperationException` / `IllegalStateException`
     checks into compile-time guarantees and keeping `sort_order_id = None` as
     required by the Iceberg spec.
   - Reuses the same `FormatModel<D, S>` registration rather than requiring a
     separate `PositionDelete<D>` wrapper model in the registry.

### 3.7 `FormatModelRegistry`

`FormatModelRegistry` supports both isolated instances (for per-table injection and
hermetic unit tests) and a shared built-in default:

```rust
#[derive(Clone, Debug)]
pub struct FormatModelRegistry {
    models: Arc<RwLock<HashMap<(DataFileFormat, TypeId), RegisteredModel>>>,
}

impl FormatModelRegistry {
    /// Creates an empty registry with no registered models.
    pub fn new() -> Self;

    /// Creates a registry pre-populated with built-in format models
    /// (`ParquetFormatModel` and `AvroFormatModel` for Arrow `RecordBatch`).
    pub fn with_builtin() -> Self;

    /// Returns a reference to the shared built-in registry.
    pub fn default_registry() -> &'static Self;

    /// Registers a `FormatModel<D, S>`. Fails with `ErrorKind::DataInvalid` if a
    /// model is already registered for `(model.format(), TypeId::of::<D>())`.
    pub fn register<D, S>(&self, model: Arc<dyn FormatModel<D, S>>) -> Result<()>
    where
        D: Send + 'static,
        S: Send + Sync + 'static;

    /// Looks up the `FormatModel<D, S>` for `format`.
    pub fn model<D, S>(&self, format: DataFileFormat) -> Result<Arc<dyn FormatModel<D, S>>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static;

    pub fn read_builder<D, S>(
        &self,
        format: DataFileFormat,
        input_file: InputFile,
    ) -> Result<ReadBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static;

    pub fn write_builder<D, S>(
        &self,
        format: DataFileFormat,
        output_file: OutputFile,
    ) -> Result<ModelWriteBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static;

    pub fn data_write_builder<D, S>(
        &self,
        format: DataFileFormat,
        output_file: OutputFile,
    ) -> Result<DataWriteBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static;

    pub fn equality_delete_write_builder<D, S>(
        &self,
        format: DataFileFormat,
        output_file: OutputFile,
    ) -> Result<EqualityDeleteWriteBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static;

    pub fn position_delete_write_builder<D, S>(
        &self,
        format: DataFileFormat,
        output_file: OutputFile,
    ) -> Result<PositionDeleteWriteBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static;
}
```

---

## 4. Built-in Format Models

### 4.1 `ParquetFormatModel`

`ParquetFormatModel` implements `FormatModel<RecordBatch, ArrowSchemaRef>` for
`DataFileFormat::Parquet`:

- **Reading:** Opens the file via `ArrowFileReader`, resolves field IDs from
  embedded `PARQUET:field_id` metadata, `NameMapping`, or positional fallback,
  applies byte-range row-group splitting (`split`), row-group statistics / bloom
  filter / page-index pruning and Arrow `RowFilter` pushdown (`filter`),
  synthesizes `_pos` when projected, transforms batches via
  `RecordBatchTransformerBuilder` (type promotion, schema evolution defaults,
  column reordering, `id_to_constant`), casts to `engine_projection` when supplied,
  and decrypts PME-encrypted files from `StandardKeyMetadata`.
- **Writing:** Configures `ParquetWriter` from `write.parquet.*` properties passed
  via `set` / `set_all`, embeds custom footer key-value pairs passed via `meta` /
  `meta_all`, enforces `overwrite` preconditions before opening the output stream,
  disables string statistics truncation on position delete `file_path` columns so
  exact bounds survive, validates position-delete batch shapes when writing
  `PositionDeletes`, and configures PME `FileEncryptionProperties` when encryption
  key material is supplied.

### 4.2 `AvroFormatModel`

`AvroFormatModel` implements `FormatModel<RecordBatch, ArrowSchemaRef>` for
`DataFileFormat::Avro` on top of `arrow-avro` and `iceberg`'s Avro schema
utilities:

- **Reading:**
  - Reads the `InputFile` (or transparently decrypts AGS1 AES-GCM streams via
    `EncryptedInputFile` when `key_metadata` is provided).
  - Parses the Avro Object Container File (OCF) header and extracts `avro.schema`
    JSON, preserving Iceberg `field-id`, `element-id`, `key-id`, `value-id`, and
    `logicalType: map` attributes.
  - When `split(start, length)` is configured, scans OCF block headers using the
    16-byte sync marker without decompressing skipped blocks, retaining only blocks
    whose sync offset lies in `[first_sync >= start, start + length)` and tracking
    the skipped row count so `_pos` reflects exact file-global row positions
    (matching Java's `AvroRangeIterator` and `AvroIO.findStartingRowPos`).
  - Resolves missing field IDs via `NameMapping` or name/positional fallback,
    converts array-backed non-string maps back to Arrow `MapArray`, applies
    `RecordBatchTransformerBuilder` (projection, type promotion, schema evolution
    defaults, `id_to_constant`, `_pos`), and casts to `engine_projection` when set.
  - Accepts `filter` and `case_sensitive` as best-effort hints per the
    `ReadBuilder` contract.
- **Writing:**
  - Converts the Iceberg `Schema` via `schema_to_avro_schema` so all nested field
    IDs, logical types (`date`, `time-micros`, `timestamp-micros`,
    `timestamp-nanos`, `uuid` fixed-16, `decimal` fixed-N), and non-string
    array-backed maps conform to the Iceberg Avro spec.
  - Writes OCF files via `arrow-avro`'s `WriterBuilder` using a custom
    `AvroFormat` header writer that records `avro.schema`, `avro.codec`
    (`write.avro.compression-codec`, or `write.delete.avro.compression-codec` for
    delete files; default `gzip`/`deflate`, plus `snappy`, `zstd`, and
    `uncompressed`), `iceberg.schema`, and any `.meta()` entries (`delete-type`,
    `delete-field-ids`, caller metadata).
  - Enforces `overwrite` checks prior to writing.
  - When encryption material is provided, streams the OCF output through
    `EncryptedOutputFile` (AGS1), stamps the final ciphertext length onto
    `StandardKeyMetadata::with_file_length` for truncation protection, and omits
    `column_sizes` on `DataFileBuilder` as required by the spec for row-oriented
    formats.

---

## 5. Integration with Scan, Delete Loading, Table, and Rolling Writers

1. **`Table` and `ArrowReaderBuilder`:**
   - `TableBuilder::format_model_registry(FormatModelRegistry)` and
     `ArrowReaderBuilder::with_format_model_registry(FormatModelRegistry)` allow
     callers to supply a custom registry, defaulting to
     `FormatModelRegistry::default_registry().clone()`.
2. **`ArrowReader` (`TableScan::to_arrow`):**
   - `FileScanTaskReader` retains its specialized Parquet execution path for the
     built-in Parquet reader (preserving async footer prefetch, concurrent range
     coalescing, bloom filter pruning, page-index `RowSelection`, and row-lineage
     coalescing) and dispatches non-Parquet tasks (including `DataFileFormat::Avro`
     and any custom registered `DataFileFormat` model) through
     `FormatModelRegistry::read_builder::<RecordBatch, ArrowSchemaRef>`.
   - Because `ReadBuilder::filter` is best-effort, `FileScanTaskReader` evaluates
     residual scan and equality-delete `BoundPredicate`s on the resulting
     `RecordBatch` stream using Arrow kernels, applies positional delete / deletion
     vector masks by `_pos`, and synthesizes V3 row-lineage columns (`_row_id`,
     `_last_updated_sequence_number`).
3. **`BasicDeleteFileLoader`:**
   - Dispatches delete file reads through `FormatModelRegistry` based on
     `FileScanTaskDeleteFile::file_format()`, enabling both Parquet and Avro
     position-delete and equality-delete files during merge-on-read scans.
4. **`FormatFileWriterBuilder` (`writer::file_writer::FileWriterBuilder`):**
   - Adapts `FormatModelRegistry` + `(DataFileFormat, SchemaRef)` to the existing
     `writer::file_writer::FileWriterBuilder` trait, allowing
     `RollingFileWriterBuilder`, `DataFileWriterBuilder`,
     `EqualityDeleteFileWriterBuilder`, `PositionDeleteFileWriterBuilder`,
     `FanoutWriter`, and `ClusteredWriter` to write any registered format.

---

## 6. Encryption Model Across Formats

Iceberg uses two physical encryption schemes depending on the file format, both
represented in manifest `key_metadata` by `StandardKeyMetadata` (containing the
DEK, AAD prefix, and optional encrypted file length):

| Format | Encryption Mechanism | Write Behavior | Read Behavior |
| --- | --- | --- | --- |
| Parquet | Native Parquet Modular Encryption (PME) | Configures `FileEncryptionProperties` with DEK and AAD prefix; stores encoded `StandardKeyMetadata` on `DataFile` | Decodes `StandardKeyMetadata` into `FileDecryptionProperties` |
| Avro | AES-GCM Stream (AGS1) | Wraps `OutputFile` in `EncryptedOutputFile`; updates `StandardKeyMetadata` with final ciphertext `file_length` | Decodes `StandardKeyMetadata` and wraps `InputFile` in `EncryptedInputFile` (verifying ciphertext length) |

In Java, `FormatModel.writeBuilder` accepts `org.apache.iceberg.encryption.EncryptedOutputFile`,
which is an interface abstracting over both stream-encrypted files and
`NativelyEncryptedFile` wrappers. In `iceberg-rust`,
`crate::encryption::EncryptedOutputFile` is a concrete AGS1 stream wrapper. Passing
plain `OutputFile` to `write_builder` and supplying encryption material via
`key_metadata(StandardKeyMetadata)` or `file_encryption_key(SecureKey)` +
`aad_prefix` keeps the builder interface uniform without conflating AGS1 stream
encryption with native PME. Formats that do not support encryption return
`ErrorKind::FeatureUnsupported` from `build()` when encryption keys are set.

---

## 7. Differences from Iceberg Java

| Aspect | Iceberg Java | Iceberg Rust (`iceberg::formats`) | Rationale |
| --- | --- | --- | --- |
| Reader output | `CloseableIterable<D>` (sync) | `BoxBatchStream<D>` (async `Stream`) | All `FileIO` operations in `iceberg-rust` are async |
| Type tokens | `Class<? extends D>`, `Class<S>` with unchecked casts | Compile-time `TypeId::of::<D>()` and `TypeId::of::<S>()` | Type-safe dispatch with zero `unsafe` |
| Builder surface | Single `ReadBuilder` / `ModelWriteBuilder` Java interfaces | Wrapper structs (`ReadBuilder`, `ModelWriteBuilder`) over `&mut self` traits | Enables generic `impl Into` helpers and non-breaking default trait methods |
| Content write builders | Shared `FileWriterBuilder<W, S>` throwing runtime `UnsupportedOperationException` | Distinct `DataWriteBuilder`, `EqualityDeleteWriteBuilder`, `PositionDeleteWriteBuilder` | Invalid options (e.g., `schema` on position deletes) fail to compile |
| Position delete model | Separate `PositionDelete<D>` `FormatModel` registration | Reuses the format's `FormatModel<D, S>` with `position_delete_schema()` | Avoids duplicate registrations and raw-type erasure |
| Registry scope | Process-wide mutable static map only | `FormatModelRegistry` value (`Clone`) + `default_registry()` | Supports per-table overrides and isolated concurrent tests |
| Encryption input | `EncryptedOutputFile` interface | `OutputFile` + `StandardKeyMetadata` / `SecureKey` | Separates AGS1 stream wrapper from native PME |
| Container reuse | `ReadBuilder.reuseContainers()` | Omitted | Rust ownership and `Arc`-sliced Arrow buffers make in-place row mutation across stream items unnecessary |
| Metrics config | `metricsConfig(MetricsConfig)` | Deferred (properties passed via `set`/`set_all`) | `MetricsConfig` type does not yet exist in `iceberg-rust`; can be added as a defaulted method later |

---

## 8. Compatibility Testing and Rollout Plan

### 8.1 Parameterized Format Compatibility Tests

Following Java's `ReadFormatModelTests` and `BaseFormatModelTests`, format
implementations are validated by a shared test suite parameterized over
`[DataFileFormat::Parquet, DataFileFormat::Avro]`:

- `FormatModelRegistry` registration, duplicate rejection, engine-schema mismatch
  rejection, and isolated vs default registry behavior.
- Data file write/read round-trips across primitive and nested types (`struct`,
  `list`, string-keyed and non-string-keyed `map`, `decimal`, `uuid`, temporal
  types), with and without explicit `engine_schema` / `engine_projection`.
- Column projection, schema evolution (added optional columns, `initial_default`,
  reordered columns, `int -> long` and `float -> double` promotion), and
  `id_to_constant` injection.
- `EqualityDeleteWriter` and `PositionDeleteWriter` round-trips, metadata headers
  (`delete-type`, `delete-field-ids`), and validation errors.
- `overwrite` disabled (default failure when target exists) vs enabled.
- Format configuration properties (`set` / `set_all`) and custom file metadata
  (`meta` / `meta_all`).
- Split reading (`split(start, length)`) and `NameMapping` resolution on files
  written without field IDs.
- Encrypted write/read round-trips (PME for Parquet, AGS1 for Avro) and rejection
  of unauthenticated plaintext reads.
- End-to-end `TableScan::to_arrow` over tables containing Parquet and Avro data
  files and delete files.

### 8.2 Rollout Plan

1. **Phase 1 (Initial Implementation):** Land `iceberg::formats` with
   `FormatModel`, `FormatModelRegistry`, `ReadBuilder`, `ModelWriteBuilder`,
   content writers, `FormatFileWriterBuilder`, `ParquetFormatModel`,
   `AvroFormatModel`, scan and delete-loader dispatch, and the parameterized
   Parquet + Avro test suite. Existing `ParquetWriterBuilder` and `ArrowReader`
   APIs remain intact.
2. **Phase 2 (Write-Path & Catalog Wiring):** Wire `cow_rewrite` and table-level
   writer helpers to resolve `write.format.default` and
   `write.delete.format.default` through `Table::format_model_registry()`.
3. **Phase 3 (Additional Formats & Crate Modularization):** Integrate additional
   formats (ORC, Vortex, Lance) as external or optional crates registering
   `FormatModel` implementations, and add `MetricsConfig` once available.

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

//! Parquet file format model for Apache Iceberg.
//!
//! Register [`ParquetFormatModel`] with a table's format registry.
//!
//! ```
//! use iceberg::formats::FormatModelRegistry;
//! use iceberg::formats::parquet::ParquetFormatModel;
//! use iceberg::table::Table;
//!
//! let registry = FormatModelRegistry::new();
//! registry.register(ParquetFormatModel::default())?;
//! let table_builder = Table::builder().format_model_registry(registry);
//! # Ok::<(), iceberg::Error>(())
//! ```

mod read;
mod write;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef as ArrowSchemaRef;
pub use read::ParquetReaderBuilder;
pub use write::{ParquetAppenderBuilder, ParquetFileAppender};

use crate::formats::FormatModel;
use crate::spec::DataFileFormat;

/// [`FormatModel`] for reading and writing Parquet files as Arrow [`RecordBatch`]es.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct ParquetFormatModel;

impl ParquetFormatModel {
    /// Creates a new [`ParquetFormatModel`].
    pub fn new() -> Self {
        Self
    }
}

impl FormatModel for ParquetFormatModel {
    type Data = RecordBatch;
    type Schema = ArrowSchemaRef;
    type ReaderBuilder = ParquetReaderBuilder;
    type AppenderBuilder = ParquetAppenderBuilder;

    fn format(&self) -> DataFileFormat {
        DataFileFormat::Parquet
    }

    fn reader_builder(&self) -> Self::ReaderBuilder {
        ParquetReaderBuilder
    }

    fn appender_builder(&self) -> Self::AppenderBuilder {
        ParquetAppenderBuilder
    }
}

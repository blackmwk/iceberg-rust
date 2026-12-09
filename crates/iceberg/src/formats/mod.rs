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

//! Pluggable File Format API for reading and writing Iceberg data and delete files.
//!
//! Applications register models from `iceberg-format-parquet` and `iceberg-format-avro`
//! with a [`FormatModelRegistry`]. Core Parquet table scans also work with an empty registry.

/// Shared Arrow operations for implementing format models.
pub mod arrow;
mod model;
mod read;
mod registry;
mod write;

#[cfg(test)]
mod tests;

pub use model::FormatModel;
pub use read::{BoxBatchStream, FormatReadBuilder, ReadBuilder};
pub use registry::FormatModelRegistry;
pub use write::{
    DataWriteBuilder, DataWriter, EqualityDeleteWriteBuilder, EqualityDeleteWriter, FileAppender,
    FormatFileWriter, FormatFileWriterBuilder, FormatWriteBuilder, ModelWriteBuilder,
    PositionDeleteWriteBuilder, PositionDeleteWriter, ensure_output_writable,
    resolve_encryption_key_metadata,
};

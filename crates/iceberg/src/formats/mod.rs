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
//! Implement [`FormatModel`] with concrete reader and writer builders for an engine's
//! data and schema types. Each build takes a per-file [`ReaderBuilderContext`] or
//! [`WriterBuilderContext`]. A [`FormatModelRegistry`] exposes the same implementations
//! through the shared, object-safe traits in [`dynamic`].

mod model;
mod read;
mod registry;
#[cfg(test)]
mod test_utils;
mod write;

/// Object-safe adapters for registered format models and their file appenders.
pub mod dynamic {
    pub use super::model::{DynFormatModel, DynFormatModelRef};
    pub use super::write::DynFileAppender;
}

pub use model::FormatModel;
pub use read::{
    BoxBatchStream, BoxFileReader, FileReader, FileReaderBuilder, ReadBuilder, ReaderBuilderContext,
};
pub use registry::FormatModelRegistry;
pub use write::{
    ClusteredWriter, ContentWriter, ContentWriterBuilder, ContentWriterConfig, DataFileAppender,
    DataWriteBuilder, DataWriter, DataWriterBuilder, EqualityDeleteFileAppender,
    EqualityDeleteWriteBuilder, EqualityDeleteWriter, EqualityDeleteWriterBuilder, FanoutWriter,
    FileAppender, FormatWriteBuilder, ModelWriteBuilder, PartitionedWriter,
    PositionDeleteFileAppender, PositionDeleteWriteBuilder, PositionDeleteWriter,
    PositionDeleteWriterBuilder, RollingFileAppender, WriterBuilderContext, ensure_output_writable,
    resolve_encryption_key_metadata,
};

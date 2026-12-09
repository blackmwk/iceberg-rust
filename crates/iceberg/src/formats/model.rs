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

use std::fmt::Debug;

use super::{ModelWriteBuilder, ReadBuilder};
use crate::io::{InputFile, OutputFile};
use crate::spec::DataFileFormat;

/// Bridges a physical [`DataFileFormat`] and an in-memory data representation `D`
/// with engine schema representation `S`.
pub trait FormatModel<D, S = ()>: Debug + Send + Sync + 'static
where
    D: Send + 'static,
    S: Send + Sync + 'static,
{
    /// Physical file format read and written by this model.
    fn format(&self) -> DataFileFormat;

    /// Creates a reader builder for `input_file`.
    fn read_builder(&self, input_file: InputFile) -> ReadBuilder<D, S>;

    /// Creates a physical writer builder for `output_file`.
    fn write_builder(&self, output_file: OutputFile) -> ModelWriteBuilder<D, S>;
}

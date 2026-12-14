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
use std::fmt;
use std::sync::Arc;

use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::{Future, Stream, StreamExt};
use typed_builder::TypedBuilder;

use crate::Result;
use crate::expr::BoundPredicate;
use crate::io::InputFile;
use crate::spec::{Literal, NameMapping, SchemaRef};

/// Boxed async stream of batches or records yielded by a format reader.
pub type BoxBatchStream<D> = BoxStream<'static, Result<D>>;

/// Stream of records or batches decoded from one file.
pub trait FileReader: Stream<Item = Result<Self::Data>> + Send + 'static {
    /// In-memory record or batch yielded by the stream.
    type Data: Send + 'static;
}

impl<D, R> FileReader for R
where
    D: Send + 'static,
    R: Stream<Item = Result<D>> + Send + 'static,
{
    type Data = D;
}

/// Input file and options for one read.
#[derive(TypedBuilder)]
#[builder(field_defaults(setter(prefix = "with_")))]
#[non_exhaustive]
pub struct ReaderBuilderContext<S> {
    input_file: InputFile,
    #[builder(default, setter(strip_option))]
    split: Option<(u64, u64)>,
    #[builder(default, setter(strip_option))]
    projected_schema: Option<SchemaRef>,
    #[builder(default, setter(strip_option))]
    engine_projection: Option<S>,
    #[builder(default = true)]
    case_sensitive: bool,
    #[builder(default, setter(strip_option))]
    filter: Option<BoundPredicate>,
    #[builder(default)]
    properties: HashMap<String, String>,
    #[builder(default, setter(strip_option))]
    batch_size: Option<usize>,
    #[builder(default)]
    id_to_constant: HashMap<i32, Literal>,
    #[builder(default, setter(strip_option))]
    name_mapping: Option<Arc<NameMapping>>,
    #[builder(default, setter(strip_option, into))]
    key_metadata: Option<Vec<u8>>,
}

impl<S> ReaderBuilderContext<S> {
    /// Creates a context for reading the whole file with default options.
    pub fn new(input_file: InputFile) -> Self {
        Self::builder().with_input_file(input_file).build()
    }

    /// File to read.
    pub fn input_file(&self) -> &InputFile {
        &self.input_file
    }

    /// Byte range as a start offset and length.
    pub fn split(&self) -> Option<(u64, u64)> {
        self.split
    }

    /// Iceberg schema to project.
    pub fn projected_schema(&self) -> Option<&SchemaRef> {
        self.projected_schema.as_ref()
    }

    /// Engine schema to project.
    pub fn engine_projection(&self) -> Option<&S> {
        self.engine_projection.as_ref()
    }

    /// Whether field matching and predicate binding are case-sensitive.
    pub fn case_sensitive(&self) -> bool {
        self.case_sensitive
    }

    /// Best-effort pushdown predicate. Callers apply residuals for exact filtering.
    pub fn filter(&self) -> Option<&BoundPredicate> {
        self.filter.as_ref()
    }

    /// Format-specific reader properties.
    pub fn properties(&self) -> &HashMap<String, String> {
        &self.properties
    }

    /// Target number of records per batch.
    pub fn batch_size(&self) -> Option<usize> {
        self.batch_size
    }

    /// Metadata-derived constant values keyed by Iceberg field ID.
    pub fn id_to_constant(&self) -> &HashMap<i32, Literal> {
        &self.id_to_constant
    }

    /// Field ID mapping for files without embedded IDs.
    pub fn name_mapping(&self) -> Option<&Arc<NameMapping>> {
        self.name_mapping.as_ref()
    }

    /// Encoded [`StandardKeyMetadata`](crate::encryption::StandardKeyMetadata) for decryption.
    pub fn key_metadata(&self) -> Option<&[u8]> {
        self.key_metadata.as_deref()
    }

    /// Transfers the input file to the reader.
    pub fn into_input_file(self) -> InputFile {
        self.input_file
    }

    /// Takes the engine projection for the output stream.
    pub fn take_engine_projection(&mut self) -> Option<S> {
        self.engine_projection.take()
    }

    /// Takes the pushdown predicate for the file reader.
    pub fn take_filter(&mut self) -> Option<BoundPredicate> {
        self.filter.take()
    }
}

/// Opens a typed reader for one input file.
pub trait FormatReadBuilder: Send + Sync + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;
    /// Stream returned by this builder.
    type Reader: FileReader<Data = Self::Data>;

    /// Opens the input file using the supplied options.
    fn build(
        &self,
        context: ReaderBuilderContext<Self::Schema>,
    ) -> impl Future<Output = Result<Self::Reader>> + Send;
}

/// A [`FormatReadBuilder`] with its concrete stream type erased.
pub trait DynFormatReadBuilder: Send + Sync + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;

    /// Opens a stream for this input file.
    fn build(
        &self,
        context: ReaderBuilderContext<Self::Schema>,
    ) -> BoxFuture<'_, Result<BoxBatchStream<Self::Data>>>;
}

impl<B: FormatReadBuilder> DynFormatReadBuilder for B {
    type Data = B::Data;
    type Schema = B::Schema;

    fn build(
        &self,
        context: ReaderBuilderContext<B::Schema>,
    ) -> BoxFuture<'_, Result<BoxBatchStream<B::Data>>> {
        Box::pin(async move { Ok(FormatReadBuilder::build(self, context).await?.boxed()) })
    }
}

/// Fluent builder for reading an [`InputFile`](crate::io::InputFile) into `D`.
pub struct ReadBuilder<D, S = ()> {
    builder: Arc<dyn DynFormatReadBuilder<Data = D, Schema = S>>,
    context: ReaderBuilderContext<S>,
}

impl<D, S> fmt::Debug for ReadBuilder<D, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadBuilder").finish_non_exhaustive()
    }
}

impl<D, S> ReadBuilder<D, S>
where
    D: Send + 'static,
    S: Send + Sync + 'static,
{
    pub(crate) fn new(
        builder: Arc<dyn DynFormatReadBuilder<Data = D, Schema = S>>,
        input_file: InputFile,
    ) -> Self {
        Self {
            builder,
            context: ReaderBuilderContext::new(input_file),
        }
    }

    /// Restricts the read to the byte range `[start, start + length)`.
    pub fn split(mut self, start: u64, length: u64) -> Self {
        self.context.split = Some((start, length));
        self
    }

    /// Sets the projected Iceberg schema.
    pub fn project(mut self, schema: SchemaRef) -> Self {
        self.context.projected_schema = Some(schema);
        self
    }

    /// Sets the engine's projected schema representation.
    pub fn engine_projection(mut self, schema: S) -> Self {
        self.context.engine_projection = Some(schema);
        self
    }

    /// Sets whether column matching and pushed-down filters are case-sensitive.
    pub fn case_sensitive(mut self, case_sensitive: bool) -> Self {
        self.context.case_sensitive = case_sensitive;
        self
    }

    /// Pushes down a bound filter predicate on a best-effort basis.
    pub fn filter(mut self, predicate: BoundPredicate) -> Self {
        self.context.filter = Some(predicate);
        self
    }

    /// Sets a format-specific reader configuration property; unknown keys are ignored.
    pub fn set(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.context.properties.insert(key.into(), value.into());
        self
    }

    /// Sets multiple format-specific reader configuration properties; unknown keys are ignored.
    pub fn set_all<I, K, V>(mut self, properties: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        for (key, value) in properties {
            self.context.properties.insert(key.into(), value.into());
        }
        self
    }

    /// Sets the target number of records per output batch.
    pub fn batch_size(mut self, batch_size: usize) -> Self {
        self.context.batch_size = Some(batch_size);
        self
    }

    /// Supplies metadata-derived constant values keyed by Iceberg field ID.
    pub fn id_to_constant(mut self, constants: HashMap<i32, Literal>) -> Self {
        self.context.id_to_constant.extend(constants);
        self
    }

    /// Sets the external-to-Iceberg field ID mapping for files without embedded field IDs.
    pub fn with_name_mapping(mut self, name_mapping: Arc<NameMapping>) -> Self {
        self.context.name_mapping = Some(name_mapping);
        self
    }

    /// Sets encoded [`StandardKeyMetadata`](crate::encryption::StandardKeyMetadata) for decrypting an encrypted file.
    pub fn with_key_metadata(mut self, key_metadata: impl Into<Vec<u8>>) -> Self {
        self.context.key_metadata = Some(key_metadata.into());
        self
    }

    /// Opens the file and returns the output stream.
    pub async fn build(self) -> Result<BoxBatchStream<D>> {
        self.builder.build(self.context).await
    }
}

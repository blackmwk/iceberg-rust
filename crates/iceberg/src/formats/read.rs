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
use std::pin::Pin;
use std::sync::Arc;

use futures::stream::BoxStream;
use futures::{Future, Stream};
use typed_builder::TypedBuilder;

use super::model::DynFormatModelRef;
use crate::Result;
use crate::encryption::SensitiveBytes;
use crate::expr::BoundPredicate;
use crate::io::InputFile;
use crate::spec::{Literal, NameMapping, SchemaRef};

/// Boxed async stream of batches or records yielded by a format reader.
pub type BoxBatchStream<D> = BoxStream<'static, Result<D>>;

/// Stream of records or batches decoded from one file.
pub trait FileReader: Stream<Item = Result<Self::Data>> + Send + 'static {
    /// In-memory record or batch yielded by the stream.
    type Data: Send + 'static;
    /// Engine schema of the decoded data.
    type Schema: Send + Sync + 'static;

    /// Returns the output schema before any records are read, including for empty files.
    fn schema(&self) -> &Self::Schema;
}

/// A file reader whose concrete stream type is erased.
pub type BoxFileReader<D, S> = Pin<Box<dyn FileReader<Data = D, Schema = S, Item = Result<D>>>>;

/// Input file and options for one read.
#[derive(TypedBuilder)]
#[builder(field_defaults(setter(prefix = "with_")))]
#[non_exhaustive]
pub struct ReaderBuilderContext<S> {
    /// File to read.
    pub input_file: InputFile,
    /// Byte range as a start offset and length.
    #[builder(default, setter(strip_option))]
    pub split: Option<(u64, u64)>,
    /// Iceberg projection, or the full file schema when omitted.
    #[builder(default, setter(strip_option))]
    pub projected_schema: Option<SchemaRef>,
    /// Optional engine representation of the projected data.
    #[builder(default, setter(strip_option))]
    pub engine_projection: Option<S>,
    /// Whether field matching and predicate binding are case-sensitive.
    #[builder(default = true)]
    pub case_sensitive: bool,
    /// Best-effort pushdown predicate. Callers apply residuals for exact filtering.
    #[builder(default, setter(strip_option))]
    pub filter: Option<BoundPredicate>,
    /// Format-specific reader properties.
    #[builder(default)]
    pub properties: HashMap<String, String>,
    /// Target number of records per batch.
    #[builder(default, setter(strip_option))]
    pub batch_size: Option<usize>,
    /// Metadata-derived constant values keyed by Iceberg field ID.
    #[builder(default)]
    pub id_to_constant: HashMap<i32, Literal>,
    /// Field ID mapping for files without embedded IDs.
    #[builder(default, setter(strip_option))]
    pub name_mapping: Option<Arc<NameMapping>>,
    /// Encoded [`StandardKeyMetadata`](crate::encryption::StandardKeyMetadata) for decryption.
    #[builder(default, setter(strip_option))]
    pub key_metadata: Option<SensitiveBytes>,
}

/// Opens a typed reader for one input file.
pub trait FileReaderBuilder: Send + Sync + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;
    /// Stream returned by this builder.
    type Reader: FileReader<Data = Self::Data, Schema = Self::Schema>;

    /// Opens the input file using the supplied options.
    fn build(
        &self,
        context: ReaderBuilderContext<Self::Schema>,
    ) -> impl Future<Output = Result<Self::Reader>> + Send;
}

/// Fluent builder for reading an [`InputFile`](crate::io::InputFile) into `D`.
pub struct ReadBuilder<D, S = ()> {
    model: DynFormatModelRef<D, S>,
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
    pub(crate) fn new(model: DynFormatModelRef<D, S>, input_file: InputFile) -> Self {
        Self {
            model,
            context: ReaderBuilderContext::builder()
                .with_input_file(input_file)
                .build(),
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
    pub fn with_key_metadata(mut self, key_metadata: impl Into<Box<[u8]>>) -> Self {
        self.context.key_metadata = Some(SensitiveBytes::new(key_metadata));
        self
    }

    /// Opens the file and returns the output stream.
    pub async fn build(self) -> Result<BoxFileReader<D, S>> {
        self.model.open_reader(self.context).await
    }
}

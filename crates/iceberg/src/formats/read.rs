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

use futures::stream::BoxStream;

use crate::Result;
use crate::expr::BoundPredicate;
use crate::spec::{Literal, NameMapping, SchemaRef};

/// Boxed async stream of batches or records yielded by a format reader.
pub type BoxBatchStream<D> = BoxStream<'static, Result<D>>;

/// Format-specific reader builder contract implemented by [`FormatModel`](super::FormatModel)s.
#[async_trait::async_trait]
pub trait FormatReadBuilder: Send {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;

    /// Restricts the read to the byte range `[start, start + length)`.
    fn split(&mut self, start: u64, length: u64);

    /// Sets the projected Iceberg schema.
    fn project(&mut self, schema: SchemaRef);

    /// Sets the engine's projected schema representation.
    fn engine_projection(&mut self, schema: Self::Schema);

    /// Sets whether column matching and pushed-down filters are case-sensitive.
    fn case_sensitive(&mut self, _case_sensitive: bool) {}

    /// Pushes down a bound filter predicate on a best-effort basis.
    ///
    /// Readers may return unfiltered or partially filtered batches; callers that
    /// require exact filtering must apply residual predicates themselves.
    fn filter(&mut self, _predicate: BoundPredicate) {}

    /// Sets a format-specific reader property. Unknown keys are ignored.
    fn set(&mut self, _key: String, _value: String) {}

    /// Sets the target number of records per output batch.
    fn batch_size(&mut self, _batch_size: usize) {}

    /// Supplies metadata-derived constant values keyed by Iceberg field ID.
    fn id_to_constant(&mut self, constants: HashMap<i32, Literal>);

    /// Sets the external-to-Iceberg field ID mapping for files lacking embedded field IDs.
    fn name_mapping(&mut self, name_mapping: Arc<NameMapping>);

    /// Sets encoded [`StandardKeyMetadata`](crate::encryption::StandardKeyMetadata) for decryption.
    fn key_metadata(&mut self, key_metadata: Vec<u8>);

    /// Opens the file and returns the output stream.
    async fn build(self: Box<Self>) -> Result<BoxBatchStream<Self::Data>>;
}

/// Fluent builder for reading an [`InputFile`](crate::io::InputFile) into `D`.
pub struct ReadBuilder<D, S = ()> {
    inner: Box<dyn FormatReadBuilder<Data = D, Schema = S>>,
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
    /// Wraps a format-specific [`FormatReadBuilder`] implementation.
    pub fn new(inner: Box<dyn FormatReadBuilder<Data = D, Schema = S>>) -> Self {
        Self { inner }
    }

    /// Restricts the read to the byte range `[start, start + length)`.
    pub fn split(mut self, start: u64, length: u64) -> Self {
        self.inner.split(start, length);
        self
    }

    /// Sets the projected Iceberg schema.
    pub fn project(mut self, schema: SchemaRef) -> Self {
        self.inner.project(schema);
        self
    }

    /// Sets the engine's projected schema representation.
    pub fn engine_projection(mut self, schema: S) -> Self {
        self.inner.engine_projection(schema);
        self
    }

    /// Sets whether column matching and pushed-down filters are case-sensitive.
    pub fn case_sensitive(mut self, case_sensitive: bool) -> Self {
        self.inner.case_sensitive(case_sensitive);
        self
    }

    /// Pushes down a bound filter predicate on a best-effort basis.
    pub fn filter(mut self, predicate: BoundPredicate) -> Self {
        self.inner.filter(predicate);
        self
    }

    /// Sets a format-specific reader configuration property; unknown keys are ignored.
    pub fn set(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.inner.set(key.into(), value.into());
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
            self.inner.set(key.into(), value.into());
        }
        self
    }

    /// Sets the target number of records per output batch.
    pub fn batch_size(mut self, batch_size: usize) -> Self {
        self.inner.batch_size(batch_size);
        self
    }

    /// Supplies metadata-derived constant values keyed by Iceberg field ID.
    pub fn id_to_constant(mut self, constants: HashMap<i32, Literal>) -> Self {
        self.inner.id_to_constant(constants);
        self
    }

    /// Sets the external-to-Iceberg field ID mapping for files without embedded field IDs.
    pub fn with_name_mapping(mut self, name_mapping: Arc<NameMapping>) -> Self {
        self.inner.name_mapping(name_mapping);
        self
    }

    /// Sets encoded [`StandardKeyMetadata`](crate::encryption::StandardKeyMetadata) for decrypting an encrypted file.
    pub fn with_key_metadata(mut self, key_metadata: impl Into<Vec<u8>>) -> Self {
        self.inner.key_metadata(key_metadata.into());
        self
    }

    /// Opens the file and returns the output stream.
    pub async fn build(self) -> Result<BoxBatchStream<D>> {
        self.inner.build().await
    }
}

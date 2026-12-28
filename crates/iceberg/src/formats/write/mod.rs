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

mod content;
mod data;
mod equality_delete;
mod partitioned;
mod position_delete;
mod rolling;

use std::collections::HashMap;
use std::fmt;

pub use content::{ContentWriter, ContentWriterBuilder, ContentWriterConfig};
pub use data::{DataWriteBuilder, DataWriter, DataWriterBuilder};
pub use equality_delete::{
    EqualityDeleteWriteBuilder, EqualityDeleteWriter, EqualityDeleteWriterBuilder,
};
use futures::Future;
use futures::future::BoxFuture;
pub use partitioned::{ClusteredWriter, FanoutWriter, PartitionedWriter};
pub use position_delete::{
    PositionDeleteWriteBuilder, PositionDeleteWriter, PositionDeleteWriterBuilder,
};
pub use rolling::RollingFileAppender;

use super::model::DynFormatModelRef;
use crate::encryption::{SecureKey, StandardKeyMetadata};
use crate::error::invalid_data;
use crate::io::{FileIO, OutputFile};
use crate::spec::{
    DEFAULT_PARTITION_SPEC_ID, DataContentType, DataFile, DataFileBuilder, PartitionKey,
    PartitionSpec, SchemaRef, SortOrder, Struct,
};
use crate::{Error, ErrorKind, Result};

/// Resolves the encryption key and AAD prefix for a single output file.
pub fn resolve_encryption_key_metadata(
    key_metadata: Option<StandardKeyMetadata>,
    encryption_key: Option<SecureKey>,
    aad_prefix: Option<Box<[u8]>>,
) -> Result<Option<StandardKeyMetadata>> {
    match (key_metadata, encryption_key, aad_prefix) {
        (None, None, None) => Ok(None),
        (None, None, Some(_)) => Err(invalid_data!(
            "AAD prefix cannot be set without a file encryption key or key metadata"
        )),
        (Some(km), None, None) => Ok(Some(km)),
        (Some(km), None, Some(aad)) => Ok(Some(km.with_aad_prefix(&aad))),
        (existing, Some(key), aad) => {
            let mut km = StandardKeyMetadata::from(key);
            if let Some(aad) = aad {
                km = km.with_aad_prefix(&aad);
            } else if let Some(prev) = existing.as_ref().and_then(|m| m.aad_prefix()) {
                km = km.with_aad_prefix(prev);
            }
            Ok(Some(km))
        }
    }
}

/// Controls how an appender handles an existing output file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FileCreationMode {
    /// Check for an existing file before writing and fail if found.
    ///
    /// This check is separate from file creation. Concurrent writers must use unique paths.
    #[default]
    FailIfExists,
    /// Allow replacing an existing file without checking for it first.
    Overwrite,
}

/// Checks the output path according to the file creation mode.
pub async fn ensure_output_writable(
    output_file: &OutputFile,
    creation_mode: FileCreationMode,
) -> Result<()> {
    match creation_mode {
        FileCreationMode::FailIfExists if output_file.exists().await? => Err(Error::new(
            ErrorKind::PreconditionFailed,
            format!(
                "Already exists, cannot overwrite: {}",
                output_file.location()
            ),
        )),
        FileCreationMode::FailIfExists | FileCreationMode::Overwrite => Ok(()),
    }
}

/// Appends records or batches and returns the resulting metadata on close.
pub trait FileAppender: Send {
    /// In-memory record or batch accepted by this appender.
    type Data: Send + 'static;
    /// Metadata returned by [`close`](Self::close).
    type Output: Send;

    /// Appends a batch or record to the open file.
    fn write<'a>(&'a mut self, data: &'a Self::Data) -> impl Future<Output = Result<()>> + Send;

    /// Number of rows in the current file, or zero if no file is open.
    fn current_row_num(&self) -> usize;

    /// Encoded bytes in the current file, or zero if no file is open.
    ///
    /// For data still being encoded, include an estimate of its encoded size.
    /// Exclude the memory occupied by the input batches.
    fn current_written_size(&self) -> usize;

    /// Finishes writing and returns the metadata for the completed file or files.
    /// On failure, attempt to abort active work before returning the error.
    fn close(self) -> impl Future<Output = Result<Self::Output>> + Send;

    /// Abandons active output without finalizing it. Call this explicitly when
    /// abandoning a write, including after a write error. Drop cannot await cleanup.
    /// Cancel uploads and discard partial files where the storage backend permits.
    /// The caller remains responsible for completed files from earlier rolls.
    fn abort(self) -> impl Future<Output = Result<()>> + Send;
}

/// Object-safe adapter for a [`FileAppender`] with a known input and output type.
pub trait DynFileAppender: Send + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;

    /// Metadata returned by [`close`](Self::close).
    type Output: Send;

    /// Appends a record or batch to the open file.
    fn write<'a>(&'a mut self, data: &'a Self::Data) -> BoxFuture<'a, Result<()>>;
    /// Number of rows in the current file, or zero if no file is open.
    fn current_row_num(&self) -> usize;
    /// Encoded size of the current file, as defined by [`FileAppender::current_written_size`].
    fn current_written_size(&self) -> usize;
    /// Finishes writing and returns the metadata for the completed file or files.
    fn close(self: Box<Self>) -> BoxFuture<'static, Result<Self::Output>>;
    /// Abandons active output as defined by [`FileAppender::abort`].
    fn abort(self: Box<Self>) -> BoxFuture<'static, Result<()>>;
}

/// A type-erased appender that accepts `D` and returns `O` on close.
pub type BoxFileAppender<D, O> = Box<dyn DynFileAppender<Data = D, Output = O>>;

impl<W: FileAppender + 'static> DynFileAppender for W {
    type Data = W::Data;
    type Output = W::Output;

    fn write<'a>(&'a mut self, data: &'a W::Data) -> BoxFuture<'a, Result<()>> {
        Box::pin(FileAppender::write(self, data))
    }

    fn current_row_num(&self) -> usize {
        FileAppender::current_row_num(self)
    }

    fn current_written_size(&self) -> usize {
        FileAppender::current_written_size(self)
    }

    fn close(self: Box<Self>) -> BoxFuture<'static, Result<Self::Output>> {
        Box::pin(FileAppender::close(*self))
    }

    fn abort(self: Box<Self>) -> BoxFuture<'static, Result<()>> {
        Box::pin(FileAppender::abort(*self))
    }
}

/// Appends to one physical file opened through a registered model.
pub struct ModelAppender<D>(BoxFileAppender<D, DataFileBuilder>);

impl<D: Send + 'static> FileAppender for ModelAppender<D> {
    type Data = D;
    type Output = DataFileBuilder;

    fn write<'a>(&'a mut self, data: &'a D) -> impl Future<Output = Result<()>> + Send {
        self.0.write(data)
    }

    fn current_row_num(&self) -> usize {
        self.0.current_row_num()
    }

    fn current_written_size(&self) -> usize {
        self.0.current_written_size()
    }

    fn close(self) -> impl Future<Output = Result<DataFileBuilder>> + Send {
        self.0.close()
    }

    fn abort(self) -> impl Future<Output = Result<()>> + Send {
        self.0.abort()
    }
}

/// Storage, destination and options for a physical file.
#[derive(Clone)]
#[non_exhaustive]
pub struct AppenderBuilderContext<S> {
    /// Storage used to create the output file.
    pub file_io: FileIO,
    /// Absolute path of the file to write.
    pub output_path: String,
    /// Iceberg schema of the file.
    pub schema: Option<SchemaRef>,
    /// Engine schema accepted by the writer.
    pub engine_schema: Option<S>,
    /// Iceberg content type to record in the file metadata.
    pub content: DataContentType,
    /// Format-specific writer properties.
    pub properties: HashMap<String, String>,
    /// Key-value entries for the file header or footer.
    pub metadata: HashMap<String, String>,
    /// How to handle an existing file at the output path.
    pub creation_mode: FileCreationMode,
    /// Key metadata for encrypting the file.
    pub key_metadata: Option<StandardKeyMetadata>,
    /// Data encryption key for the file.
    pub encryption_key: Option<SecureKey>,
    /// Additional authenticated data prefix for encryption.
    pub aad_prefix: Option<Box<[u8]>>,
}

impl<S> AppenderBuilderContext<S> {
    /// Creates a context for writing a new data file with default options.
    pub fn new(file_io: FileIO, output_path: impl Into<String>) -> Self {
        Self {
            file_io,
            output_path: output_path.into(),
            schema: None,
            engine_schema: None,
            content: DataContentType::Data,
            properties: HashMap::new(),
            metadata: HashMap::new(),
            creation_mode: FileCreationMode::default(),
            key_metadata: None,
            encryption_key: None,
            aad_prefix: None,
        }
    }
}

/// Opens typed file appenders for a format.
pub trait FileAppenderBuilder: Send + Sync + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;
    /// File appender returned by this builder.
    type Appender: FileAppender<Data = Self::Data, Output = DataFileBuilder> + 'static;

    /// Opens the output file using the supplied options.
    fn build(
        &self,
        context: AppenderBuilderContext<Self::Schema>,
    ) -> impl Future<Output = Result<Self::Appender>> + Send;
}

impl<D: Send + 'static, S: Send + Sync + 'static> FileAppenderBuilder for DynFormatModelRef<D, S> {
    type Data = D;
    type Schema = S;
    type Appender = ModelAppender<D>;

    async fn build(&self, context: AppenderBuilderContext<S>) -> Result<Self::Appender> {
        self.open_writer(context).await.map(ModelAppender)
    }
}

/// Fluent builder for creating a format-specific [`FileAppender`].
pub struct ModelAppenderBuilder<D, S = ()> {
    model: DynFormatModelRef<D, S>,
    context: AppenderBuilderContext<S>,
}

impl<D, S> fmt::Debug for ModelAppenderBuilder<D, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelAppenderBuilder")
            .finish_non_exhaustive()
    }
}

impl<D, S> ModelAppenderBuilder<D, S>
where
    D: Send + 'static,
    S: Send + Sync + 'static,
{
    pub(crate) fn new(model: DynFormatModelRef<D, S>, context: AppenderBuilderContext<S>) -> Self {
        Self { model, context }
    }

    /// Sets the Iceberg schema of the file to write.
    pub fn schema(mut self, schema: SchemaRef) -> Self {
        self.context.schema = Some(schema);
        self
    }

    /// Sets the engine-specific schema representation accepted by the writer.
    pub fn engine_schema(mut self, schema: S) -> Self {
        self.context.engine_schema = Some(schema);
        self
    }

    /// Sets the target Iceberg file content type.
    pub fn content(mut self, content: DataContentType) -> Self {
        self.context.content = content;
        self
    }

    /// Sets a writer configuration property; unknown keys are ignored.
    pub fn set(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.context.properties.insert(key.into(), value.into());
        self
    }

    /// Sets a key-value entry in the created file's metadata.
    pub fn meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.context.metadata.insert(key.into(), value.into());
        self
    }

    /// Sets multiple key-value entries in the created file's metadata.
    pub fn meta_all<I, K, V>(mut self, properties: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        for (key, value) in properties {
            self.context.metadata.insert(key.into(), value.into());
        }
        self
    }

    /// Allows overwriting the target file if it already exists.
    pub fn overwrite(mut self) -> Self {
        self.context.creation_mode = FileCreationMode::Overwrite;
        self
    }

    /// Sets [`StandardKeyMetadata`] for encrypting the file.
    pub fn key_metadata(mut self, key_metadata: StandardKeyMetadata) -> Self {
        self.context.key_metadata = Some(key_metadata);
        self
    }

    /// Sets the Data Encryption Key used to encrypt the file.
    pub fn with_file_encryption_key(mut self, encryption_key: SecureKey) -> Self {
        self.context.encryption_key = Some(encryption_key);
        self
    }

    /// Sets the AAD prefix used when encrypting the file.
    pub fn with_aad_prefix(mut self, aad_prefix: impl Into<Box<[u8]>>) -> Self {
        self.context.aad_prefix = Some(aad_prefix.into());
        self
    }

    /// Validates configuration and opens a [`FileAppender`].
    pub async fn build(self) -> Result<BoxFileAppender<D, DataFileBuilder>> {
        self.model.open_writer(self.context).await
    }

    async fn build_file(
        self,
        finish: impl FnOnce(DataFileBuilder) -> Result<DataFile> + Send,
    ) -> Result<impl FileAppender<Data = D, Output = DataFile> + fmt::Debug> {
        Ok(SingleFileAppender {
            appender: self.build().await?,
            finish,
        })
    }
}

struct SingleFileAppender<D, F> {
    appender: BoxFileAppender<D, DataFileBuilder>,
    finish: F,
}

impl<D, F> fmt::Debug for SingleFileAppender<D, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SingleFileAppender").finish_non_exhaustive()
    }
}

impl<D: Send + 'static, F> FileAppender for SingleFileAppender<D, F>
where F: FnOnce(DataFileBuilder) -> Result<DataFile> + Send
{
    type Data = D;
    type Output = DataFile;

    fn write<'a>(&'a mut self, data: &'a D) -> impl Future<Output = Result<()>> + Send {
        self.appender.write(data)
    }

    fn current_row_num(&self) -> usize {
        self.appender.current_row_num()
    }

    fn current_written_size(&self) -> usize {
        self.appender.current_written_size()
    }

    async fn close(self) -> Result<DataFile> {
        (self.finish)(self.appender.close().await?)
    }

    async fn abort(self) -> Result<()> {
        self.appender.abort().await
    }
}

struct ContentMetadata {
    spec_id: i32,
    partition: Struct,
    sort_order_id: Option<i32>,
}

impl ContentMetadata {
    fn for_partition(key: Option<&PartitionKey>, sort_order: Option<&SortOrder>) -> Result<Self> {
        resolve_partition_metadata(
            key.map(PartitionKey::spec),
            key.map(|key| key.data().clone()),
            sort_order,
        )
    }

    fn build(&self, mut builder: DataFileBuilder, content: DataContentType) -> Result<DataFile> {
        builder
            .content(content)
            .partition(self.partition.clone())
            .partition_spec_id(self.spec_id);
        if let Some(id) = self.sort_order_id {
            builder.sort_order_id(id);
        }
        builder.build().map_err(|e| {
            let kind = match content {
                DataContentType::Data => "data",
                DataContentType::EqualityDeletes => "equality delete",
                DataContentType::PositionDeletes => "position delete",
            };
            invalid_data!("Failed to build {kind} file: {e}")
        })
    }
}

fn validate_partition_tuple(spec: &PartitionSpec, partition: &Struct) -> Result<()> {
    if partition.fields().len() != spec.fields().len() {
        return Err(invalid_data!(
            "Partition tuple length {} does not match spec {} field count {}",
            partition.fields().len(),
            spec.spec_id(),
            spec.fields().len()
        ));
    }
    Ok(())
}

fn resolve_partition_metadata(
    spec: Option<&PartitionSpec>,
    partition: Option<Struct>,
    sort_order: Option<&SortOrder>,
) -> Result<ContentMetadata> {
    let (spec_id, partition) = match (spec, partition) {
        (None, None) => (DEFAULT_PARTITION_SPEC_ID, Struct::empty()),
        (None, Some(part)) if part.fields().is_empty() => (DEFAULT_PARTITION_SPEC_ID, part),
        (None, Some(_)) => {
            return Err(invalid_data!(
                "Partition values provided without a partition spec"
            ));
        }
        (Some(spec), None) if spec.is_unpartitioned() => (spec.spec_id(), Struct::empty()),
        (Some(spec), None) => {
            return Err(invalid_data!(
                "Partition values are required for partitioned spec {}",
                spec.spec_id()
            ));
        }
        (Some(spec), Some(part)) => {
            validate_partition_tuple(spec, &part)?;
            (spec.spec_id(), part)
        }
    };

    let sort_order_id = sort_order
        .filter(|order| !order.is_unsorted())
        .and_then(|order| i32::try_from(order.order_id).ok());

    Ok(ContentMetadata {
        spec_id,
        partition,
        sort_order_id,
    })
}

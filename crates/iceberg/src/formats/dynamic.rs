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

//! Object-safe adapters for sharing format models and builders through [`Arc`].

use std::fmt::Debug;
use std::sync::Arc;

use futures::StreamExt;
use futures::future::BoxFuture;

use super::{
    BoxBatchStream, FileAppender, FormatModel, FormatReadBuilder, FormatWriteBuilder,
    ReaderBuilderContext, WriterBuilderContext,
};
use crate::Result;
use crate::spec::{DataFileBuilder, DataFileFormat};

/// A [`FormatModel`] with its concrete builder types erased.
pub trait DynFormatModel: Debug + Send + Sync + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;

    /// Physical file format provided by the model.
    fn format(&self) -> DataFileFormat;
    /// Returns a shared reader builder.
    fn read_builder(
        &self,
    ) -> Arc<dyn DynFormatReadBuilder<Data = Self::Data, Schema = Self::Schema>>;
    /// Returns a shared writer builder.
    fn write_builder(
        &self,
    ) -> Arc<dyn DynFormatWriteBuilder<Data = Self::Data, Schema = Self::Schema>>;
}

impl<M: FormatModel> DynFormatModel for M {
    type Data = M::Data;
    type Schema = M::Schema;

    fn format(&self) -> DataFileFormat {
        FormatModel::format(self)
    }

    fn read_builder(&self) -> Arc<dyn DynFormatReadBuilder<Data = M::Data, Schema = M::Schema>> {
        Arc::new(FormatModel::read_builder(self))
    }

    fn write_builder(&self) -> Arc<dyn DynFormatWriteBuilder<Data = M::Data, Schema = M::Schema>> {
        Arc::new(FormatModel::write_builder(self))
    }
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

/// A [`FormatWriteBuilder`] with its concrete appender type erased.
pub trait DynFormatWriteBuilder: Send + Sync + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;

    /// Opens an appender for this output file.
    fn build(
        &self,
        context: WriterBuilderContext<Self::Schema>,
    ) -> BoxFuture<'_, Result<Box<dyn DynFileAppender<Data = Self::Data>>>>;
}

impl<B: FormatWriteBuilder> DynFormatWriteBuilder for B {
    type Data = B::Data;
    type Schema = B::Schema;

    fn build(
        &self,
        context: WriterBuilderContext<B::Schema>,
    ) -> BoxFuture<'_, Result<Box<dyn DynFileAppender<Data = B::Data>>>> {
        Box::pin(async move {
            let writer = FormatWriteBuilder::build(self, context).await?;
            Ok(Box::new(writer) as Box<dyn DynFileAppender<Data = B::Data>>)
        })
    }
}

/// A [`FileAppender`] that accepts records or batches of its associated data type.
pub trait DynFileAppender: Send + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;

    /// Appends a record or batch to the open file.
    fn write<'a>(&'a mut self, data: &'a Self::Data) -> BoxFuture<'a, Result<()>>;
    /// Number of rows written to this file so far.
    fn current_row_num(&self) -> usize;
    /// Bytes buffered or flushed for this file so far.
    fn current_written_size(&self) -> usize;
    /// Finalizes the file and returns its physical metadata and statistics.
    fn close(self: Box<Self>) -> BoxFuture<'static, Result<DataFileBuilder>>;
}

impl<W: FileAppender> DynFileAppender for W {
    type Data = W::Data;

    fn write<'a>(&'a mut self, data: &'a W::Data) -> BoxFuture<'a, Result<()>> {
        Box::pin(FileAppender::write(self, data))
    }

    fn current_row_num(&self) -> usize {
        FileAppender::current_row_num(self)
    }

    fn current_written_size(&self) -> usize {
        FileAppender::current_written_size(self)
    }

    fn close(self: Box<Self>) -> BoxFuture<'static, Result<DataFileBuilder>> {
        Box::pin(FileAppender::close(*self))
    }
}

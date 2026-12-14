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
use std::sync::Arc;

use futures::future::BoxFuture;

use super::read::{BoxFileReader, FileReaderBuilder, ReaderBuilderContext};
use super::write::{DynFileAppender, FormatWriteBuilder, WriterBuilderContext};
use crate::Result;
use crate::spec::DataFileFormat;

/// Bridges a physical [`DataFileFormat`] and its in-memory data and schema types.
pub trait FormatModel: Debug + Send + Sync + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;
    /// Builder for reading this model's data.
    type ReaderBuilder: FileReaderBuilder<Data = Self::Data, Schema = Self::Schema>;
    /// Builder for writing this model's data.
    type WriterBuilder: FormatWriteBuilder<Data = Self::Data, Schema = Self::Schema>;

    /// Physical file format read and written by this model.
    fn format(&self) -> DataFileFormat;

    /// Returns a reusable builder for this model's readers.
    fn read_builder(&self) -> Self::ReaderBuilder;

    /// Returns a reusable builder for this model's file appenders.
    fn write_builder(&self) -> Self::WriterBuilder;
}

/// A [`FormatModel`] with its concrete builder types erased.
pub trait DynFormatModel: Debug + Send + Sync + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;

    /// Physical file format provided by the model.
    fn format(&self) -> DataFileFormat;
    /// Opens one file using the model's typed reader builder.
    fn open_reader(
        &self,
        context: ReaderBuilderContext<Self::Schema>,
    ) -> BoxFuture<'_, Result<BoxFileReader<Self::Data, Self::Schema>>>;

    /// Opens one file using the model's typed writer builder.
    fn open_writer(
        &self,
        context: WriterBuilderContext<Self::Schema>,
    ) -> BoxFuture<'_, Result<Box<dyn DynFileAppender<Data = Self::Data>>>>;
}

/// Shared format model for a data type and its engine schema.
pub type DynFormatModelRef<D, S> = Arc<dyn DynFormatModel<Data = D, Schema = S>>;

impl<M: FormatModel> DynFormatModel for M {
    type Data = M::Data;
    type Schema = M::Schema;

    fn format(&self) -> DataFileFormat {
        FormatModel::format(self)
    }

    fn open_reader(
        &self,
        context: ReaderBuilderContext<M::Schema>,
    ) -> BoxFuture<'_, Result<BoxFileReader<M::Data, M::Schema>>> {
        Box::pin(async move {
            let reader = self.read_builder().build(context).await?;
            Ok(Box::pin(reader) as BoxFileReader<M::Data, M::Schema>)
        })
    }

    fn open_writer(
        &self,
        context: WriterBuilderContext<M::Schema>,
    ) -> BoxFuture<'_, Result<Box<dyn DynFileAppender<Data = M::Data>>>> {
        Box::pin(async move {
            let writer = self.write_builder().build(context).await?;
            Ok(Box::new(writer) as Box<dyn DynFileAppender<Data = M::Data>>)
        })
    }
}

#[cfg(test)]
mod tests {
    use futures::TryStreamExt;

    use super::FormatModel;
    use crate::formats::test_utils::{
        CustomAppender, CustomEngineSchema, CustomFormatModel, CustomReadBuilder, CustomRow,
    };
    use crate::formats::{
        FileAppender, FileReader, FileReaderBuilder, FormatModelRegistry, FormatWriteBuilder,
        ReaderBuilderContext, WriterBuilderContext,
    };
    use crate::io::FileIO;
    use crate::spec::{DataContentType, DataFileFormat};

    #[tokio::test]
    async fn typed_builders_and_shared_model_open_independent_files() -> crate::Result<()> {
        let io = FileIO::new_with_memory();
        let model = CustomFormatModel;
        let reader = model.read_builder();
        let writer = model.write_builder();
        let registry = FormatModelRegistry::new();
        registry.register(model)?;
        let shared = registry.model::<CustomRow, CustomEngineSchema>(DataFileFormat::Orc)?;
        for id in [10, 25] {
            let path = format!("memory:///typed-{id}");
            let context = WriterBuilderContext::builder()
                .with_output_file(io.new_output(&path)?)
                .with_engine_schema(CustomEngineSchema)
                .build();
            assert_eq!(
                (context.content(), context.overwrite()),
                (DataContentType::Data, false)
            );
            let mut appender: CustomAppender = writer.build(context).await?;
            appender.write(&CustomRow(id)).await?;
            appender.close().await?;
            let context = ReaderBuilderContext::builder()
                .with_input_file(io.new_input(&path)?)
                .build();
            let stream = shared.open_reader(context).await?;
            assert_eq!(stream.schema(), &CustomEngineSchema);
            assert_eq!(stream.try_collect::<Vec<_>>().await?, [CustomRow(id)]);

            let path = format!("memory:///shared-{id}");
            let mut appender = shared
                .open_writer(WriterBuilderContext::new(io.new_output(&path)?))
                .await?;
            appender.write(&CustomRow(id)).await?;
            appender.close().await?;
            let context = ReaderBuilderContext::builder()
                .with_input_file(io.new_input(&path)?)
                .with_engine_projection(CustomEngineSchema)
                .with_batch_size(1)
                .build();
            assert_eq!(
                (context.batch_size, context.case_sensitive),
                (Some(1), true)
            );
            let stream: <CustomReadBuilder as FileReaderBuilder>::Reader =
                reader.build(context).await?;
            assert_eq!(stream.schema(), &CustomEngineSchema);
            assert_eq!(stream.try_collect::<Vec<_>>().await?, [CustomRow(id)]);
        }
        Ok(())
    }
}

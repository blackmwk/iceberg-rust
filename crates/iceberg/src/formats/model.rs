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
use super::write::{AppenderBuilderContext, BoxFileAppender, FileAppenderBuilder};
use crate::Result;
use crate::spec::{DataFileBuilder, DataFileFormat};

/// Bridges a physical [`DataFileFormat`] and its in-memory data and schema types.
pub trait FormatModel: Debug + Send + Sync + 'static {
    /// In-memory record or batch type.
    type Data: Send + 'static;
    /// Engine schema for the in-memory data.
    type Schema: Send + Sync + 'static;
    /// Builder for reading this model's data.
    type ReaderBuilder: FileReaderBuilder<Data = Self::Data, Schema = Self::Schema>;
    /// Builder for this model's file appenders.
    type AppenderBuilder: FileAppenderBuilder<Data = Self::Data, Schema = Self::Schema>;

    /// Physical file format read and written by this model.
    fn format(&self) -> DataFileFormat;

    /// Returns a reusable builder for this model's readers.
    fn reader_builder(&self) -> Self::ReaderBuilder;

    /// Returns a reusable builder for this model's file appenders.
    fn appender_builder(&self) -> Self::AppenderBuilder;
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

    /// Opens one file using the model's typed appender builder.
    fn open_writer(
        &self,
        context: AppenderBuilderContext<Self::Schema>,
    ) -> BoxFuture<'_, Result<BoxFileAppender<Self::Data, DataFileBuilder>>>;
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
            let reader = self.reader_builder().build(context).await?;
            Ok(Box::pin(reader) as BoxFileReader<M::Data, M::Schema>)
        })
    }

    fn open_writer(
        &self,
        context: AppenderBuilderContext<M::Schema>,
    ) -> BoxFuture<'_, Result<BoxFileAppender<M::Data, DataFileBuilder>>> {
        Box::pin(async move {
            let appender = self.appender_builder().build(context).await?;
            Ok(Box::new(appender) as BoxFileAppender<M::Data, DataFileBuilder>)
        })
    }
}

#[cfg(test)]
mod tests {
    use futures::TryStreamExt;

    use super::FormatModel;
    use crate::formats::test_utils::{
        CustomAppender, CustomEngineSchema, CustomFormatModel, CustomReaderBuilder, CustomRow,
    };
    use crate::formats::{
        AppenderBuilderContext, FileAppender, FileAppenderBuilder, FileCreationMode, FileReader,
        FileReaderBuilder, FormatModelRegistry, ReaderBuilderContext,
    };
    use crate::io::FileIO;
    use crate::spec::{DataContentType, DataFileFormat};

    #[tokio::test]
    async fn typed_builders_and_shared_model_open_independent_files() -> crate::Result<()> {
        let io = FileIO::new_with_memory();
        let model = CustomFormatModel;
        let reader = model.reader_builder();
        let builder = model.appender_builder();
        let registry = FormatModelRegistry::new();
        registry.register(model)?;
        let shared = registry.model::<CustomRow, CustomEngineSchema>(DataFileFormat::Orc)?;
        for id in [10, 25] {
            let path = format!("memory:///typed-{id}");
            let mut context = AppenderBuilderContext::new(io.clone(), &path);
            context.engine_schema = Some(CustomEngineSchema);
            assert_eq!(
                (context.content, context.creation_mode),
                (DataContentType::Data, FileCreationMode::FailIfExists)
            );
            let mut appender: CustomAppender = builder.build(context).await?;
            appender.write(&CustomRow(id)).await?;
            appender.close().await?;
            let context = ReaderBuilderContext::new(io.new_input(&path)?);
            let stream = shared.open_reader(context).await?;
            assert_eq!(stream.schema(), &CustomEngineSchema);
            assert_eq!(stream.try_collect::<Vec<_>>().await?, [CustomRow(id)]);

            let path = format!("memory:///shared-{id}");
            let mut appender = shared
                .open_writer(AppenderBuilderContext::new(io.clone(), &path))
                .await?;
            appender.write(&CustomRow(id)).await?;
            appender.close().await?;
            let mut context = ReaderBuilderContext::new(io.new_input(&path)?);
            assert_eq!((context.batch_size, context.case_sensitive), (None, true));
            context.engine_projection = Some(CustomEngineSchema);
            context.batch_size = Some(1);
            let stream: <CustomReaderBuilder as FileReaderBuilder>::Reader =
                reader.build(context).await?;
            assert_eq!(stream.schema(), &CustomEngineSchema);
            assert_eq!(stream.try_collect::<Vec<_>>().await?, [CustomRow(id)]);
        }
        Ok(())
    }
}

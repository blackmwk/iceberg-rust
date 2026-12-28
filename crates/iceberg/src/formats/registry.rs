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

use std::any::{Any, TypeId, type_name};
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, RwLock, RwLockReadGuard};

use super::model::{DynFormatModelRef, FormatModel};
use super::{
    AppenderBuilderContext, DataWriteBuilder, EqualityDeleteWriteBuilder, ModelAppenderBuilder,
    PositionDeleteWriteBuilder, ReaderBuilder, ReaderBuilderContext,
};
use crate::error::invalid_data;
use crate::spec::DataFileFormat;
use crate::{Error, ErrorKind, Result};

/// Identifies a format model by its file format and in-memory data type.
#[derive(Debug, PartialEq, Eq, Hash)]
struct FormatModelKey {
    /// Physical format of the data or delete file.
    file_format: DataFileFormat,
    /// Rust type of the records or batches read and written by this model.
    data_type_id: TypeId,
}

struct RegisteredModel {
    data_type_id: TypeId,
    schema_type_id: TypeId,
    model: Arc<dyn Any + Send + Sync>,
}

impl fmt::Debug for RegisteredModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RegisteredModel")
            .field("data_type_id", &self.data_type_id)
            .field("schema_type_id", &self.schema_type_id)
            .finish()
    }
}

/// Registry of [`FormatModel`](super::FormatModel) implementations keyed by file format and in-memory data type.
#[derive(Clone, Debug, Default)]
pub struct FormatModelRegistry {
    models: Arc<RwLock<HashMap<FormatModelKey, RegisteredModel>>>,
}

impl FormatModelRegistry {
    /// Creates an empty [`FormatModelRegistry`] with no registered models.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a [`FormatModel`](super::FormatModel).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::DataInvalid`] if a model is already registered for
    /// the same file format and in-memory data type.
    pub fn register<F: FormatModel>(&self, model: F) -> Result<()> {
        let format = model.format();
        let data_type_id = TypeId::of::<F::Data>();
        let key = FormatModelKey {
            file_format: format,
            data_type_id,
        };
        let mut guard = self
            .models
            .write()
            .expect("FormatModelRegistry lock poisoned");
        if let Some(existing) = guard.get(&key) {
            return Err(invalid_data!(
                "Cannot register format model for format={format} data_type={}: \
                 already registered with schema_type_id={:?}",
                type_name::<F::Data>(),
                existing.schema_type_id
            ));
        }
        let model: DynFormatModelRef<F::Data, F::Schema> = Arc::new(model);
        guard.insert(key, RegisteredModel {
            data_type_id,
            schema_type_id: TypeId::of::<F::Schema>(),
            model: Arc::new(model),
        });
        Ok(())
    }

    /// Looks up the [`FormatModel`](super::FormatModel) registered for `format` and `D`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::FeatureUnsupported`] if no model is registered for `(format, D)`,
    /// or [`ErrorKind::DataInvalid`] if the registered model expects a different engine schema `S`.
    pub fn model<D, S>(&self, format: DataFileFormat) -> Result<DynFormatModelRef<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        let models = self.models();
        Self::lookup(&models, format)?.ok_or_else(|| {
            let mut formats = models
                .keys()
                .filter(|key| key.data_type_id == TypeId::of::<D>())
                .map(|key| key.file_format.to_string())
                .collect::<Vec<_>>();
            formats.sort_unstable();
            let detail = if models.is_empty() {
                "The registry is empty.".to_owned()
            } else if formats.is_empty() {
                "No formats are registered for this data type.".to_owned()
            } else {
                format!(
                    "Available formats for this data type are [{}].",
                    formats.join(", ")
                )
            };
            Error::new(
                ErrorKind::FeatureUnsupported,
                format!(
                    "Format model is not registered for format={format} and data_type={}. {detail}",
                    type_name::<D>()
                ),
            )
        })
    }

    fn models(&self) -> RwLockReadGuard<'_, HashMap<FormatModelKey, RegisteredModel>> {
        self.models
            .read()
            .expect("FormatModelRegistry lock poisoned")
    }

    pub(crate) fn get_model<D, S>(
        &self,
        format: DataFileFormat,
    ) -> Result<Option<DynFormatModelRef<D, S>>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        Self::lookup(&self.models(), format)
    }

    fn lookup<D, S>(
        models: &HashMap<FormatModelKey, RegisteredModel>,
        format: DataFileFormat,
    ) -> Result<Option<DynFormatModelRef<D, S>>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        let key = FormatModelKey {
            file_format: format,
            data_type_id: TypeId::of::<D>(),
        };
        let Some(entry) = models.get(&key) else {
            return Ok(None);
        };
        let schema_type_id = TypeId::of::<S>();
        if entry.schema_type_id != schema_type_id {
            return Err(invalid_data!(
                "Format model for format={format} and data_type={} expects schema_type_id={:?}, got {} ({schema_type_id:?})",
                type_name::<D>(),
                entry.schema_type_id,
                type_name::<S>()
            ));
        }
        entry
            .model
            .downcast_ref::<DynFormatModelRef<D, S>>()
            .cloned()
            .map(Some)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Unexpected,
                    format!(
                        "Failed to downcast format model for format={format} and data_type={}",
                        type_name::<D>()
                    ),
                )
            })
    }

    /// Creates a [`ReaderBuilder`] for `format` and the supplied file context.
    pub fn reader_builder<D, S>(
        &self,
        format: DataFileFormat,
        context: ReaderBuilderContext<S>,
    ) -> Result<ReaderBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        Ok(ReaderBuilder::new(self.model::<D, S>(format)?, context))
    }

    /// Creates a physical [`ModelAppenderBuilder`] for `format` and the supplied file context.
    pub fn appender_builder<D, S>(
        &self,
        format: DataFileFormat,
        context: AppenderBuilderContext<S>,
    ) -> Result<ModelAppenderBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        Ok(ModelAppenderBuilder::new(
            self.model::<D, S>(format)?,
            context,
        ))
    }

    /// Creates a [`DataWriteBuilder`] for writing a [`DataFile`](crate::spec::DataFile) in `format`.
    pub fn data_write_builder<D, S>(
        &self,
        format: DataFileFormat,
        context: AppenderBuilderContext<S>,
    ) -> Result<DataWriteBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        Ok(DataWriteBuilder::new(
            self.appender_builder::<D, S>(format, context)?,
        ))
    }

    /// Creates an [`EqualityDeleteWriteBuilder`] for writing an equality delete file in `format`.
    pub fn equality_delete_write_builder<D, S>(
        &self,
        format: DataFileFormat,
        context: AppenderBuilderContext<S>,
    ) -> Result<EqualityDeleteWriteBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        Ok(EqualityDeleteWriteBuilder::new(
            self.appender_builder::<D, S>(format, context)?,
        ))
    }

    /// Creates a [`PositionDeleteWriteBuilder`] for writing a position delete file in `format`.
    pub fn position_delete_write_builder<D, S>(
        &self,
        format: DataFileFormat,
        context: AppenderBuilderContext<S>,
    ) -> Result<PositionDeleteWriteBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        Ok(PositionDeleteWriteBuilder::new(
            self.appender_builder::<D, S>(format, context)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures::TryStreamExt;

    use super::FormatModelRegistry;
    use crate::Catalog;
    use crate::formats::dynamic::BoxFileAppender;
    use crate::formats::test_utils::{CustomEngineSchema, CustomFormatModel, CustomRow};
    use crate::formats::{AppenderBuilderContext, ReaderBuilderContext};
    use crate::io::FileIO;
    use crate::memory::tests::{create_table_with_namespace, new_memory_catalog};
    use crate::spec::{DataFile, DataFileFormat, PartitionSpec, Schema};

    #[tokio::test]
    async fn catalog_registrations_reach_existing_and_reloaded_tables() -> crate::Result<()> {
        let catalog = new_memory_catalog().await;
        let table = create_table_with_namespace(&catalog).await;
        let catalog: &dyn Catalog = &catalog;
        let registry = catalog.format_model_registry();
        registry.register(CustomFormatModel)?;
        let model = registry.model::<CustomRow, CustomEngineSchema>(DataFileFormat::Orc)?;

        let reloaded = catalog.load_table(table.identifier()).await?;
        for table in [table, reloaded] {
            let from_table = table
                .format_model_registry()
                .model::<CustomRow, CustomEngineSchema>(DataFileFormat::Orc)?;
            assert!(Arc::ptr_eq(&model, &from_table));
        }

        let other = create_table_with_namespace(&new_memory_catalog().await).await;
        assert_eq!(
            other
                .format_model_registry()
                .model::<CustomRow, CustomEngineSchema>(DataFileFormat::Orc)
                .unwrap_err()
                .kind(),
            crate::ErrorKind::FeatureUnsupported,
        );
        Ok(())
    }

    #[tokio::test]
    async fn registry_registers_custom_non_arrow_model_and_isolates_instances() {
        let isolated = FormatModelRegistry::new();
        let empty = isolated
            .model::<CustomRow, CustomEngineSchema>(DataFileFormat::Orc)
            .unwrap_err();
        assert_eq!(empty.kind(), crate::ErrorKind::FeatureUnsupported);
        assert!(empty.message().ends_with("The registry is empty."));

        isolated.register(CustomFormatModel).unwrap();
        let wrong_type = isolated
            .model::<(), CustomEngineSchema>(DataFileFormat::Orc)
            .unwrap_err();
        assert_eq!(wrong_type.kind(), crate::ErrorKind::FeatureUnsupported);
        assert_eq!(
            wrong_type.message(),
            "Format model is not registered for format=orc and data_type=(). \
             No formats are registered for this data type."
        );
        assert_eq!(
            isolated
                .model::<CustomRow, ()>(DataFileFormat::Orc)
                .unwrap_err()
                .kind(),
            crate::ErrorKind::DataInvalid,
        );
        assert!(
            FormatModelRegistry::new()
                .model::<CustomRow, CustomEngineSchema>(DataFileFormat::Orc)
                .is_err()
        );

        let file_io = FileIO::new_with_memory();
        let path = "memory:///custom/data.orc";
        let schema = Arc::new(Schema::builder().build().unwrap());
        let spec = PartitionSpec::builder(schema.clone())
            .with_spec_id(3)
            .build()
            .unwrap();
        let mut context = AppenderBuilderContext::new(file_io.clone(), path);
        context.schema = Some(schema.clone());
        let appender = isolated
            .data_write_builder::<CustomRow, CustomEngineSchema>(DataFileFormat::Orc, context)
            .unwrap()
            .spec(spec)
            .engine_schema(CustomEngineSchema)
            .build()
            .await
            .unwrap();
        let mut writer: BoxFileAppender<CustomRow, DataFile> = Box::new(appender);
        writer.write(&CustomRow(10)).await.unwrap();
        writer.write(&CustomRow(25)).await.unwrap();
        let df = writer.close().await.unwrap();
        assert_eq!(df.file_format(), DataFileFormat::Orc);
        assert_eq!(df.record_count(), 2);
        assert_eq!(df.partition_spec_id, 3);

        let rows: Vec<CustomRow> = isolated
            .reader_builder::<CustomRow, CustomEngineSchema>(
                DataFileFormat::Orc,
                ReaderBuilderContext::new(file_io.new_input(path).unwrap()),
            )
            .unwrap()
            .project(schema)
            .engine_projection(CustomEngineSchema)
            .build()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(rows, vec![CustomRow(10), CustomRow(25)]);
    }
}

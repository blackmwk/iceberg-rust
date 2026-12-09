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
use std::sync::{Arc, LazyLock, RwLock};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef as ArrowSchemaRef;

use super::{
    DataWriteBuilder, EqualityDeleteWriteBuilder, FormatModel, ModelWriteBuilder,
    PositionDeleteWriteBuilder, ReadBuilder,
};
use crate::error::invalid_data;
use crate::io::{InputFile, OutputFile};
use crate::spec::DataFileFormat;
use crate::{Error, ErrorKind, Result};

struct RegisteredModel {
    data_type_name: &'static str,
    schema_type_id: TypeId,
    schema_type_name: &'static str,
    supports_native_scan: bool,
    model: Arc<dyn Any + Send + Sync>,
}

impl fmt::Debug for RegisteredModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RegisteredModel")
            .field("data_type", &self.data_type_name)
            .field("schema_type", &self.schema_type_name)
            .finish()
    }
}

static DEFAULT_REGISTRY: LazyLock<FormatModelRegistry> = LazyLock::new(FormatModelRegistry::new);

/// Registry mapping `(DataFileFormat, D)` pairs to [`FormatModel`] implementations.
#[derive(Clone, Debug, Default)]
pub struct FormatModelRegistry {
    models: Arc<RwLock<HashMap<(DataFileFormat, TypeId), RegisteredModel>>>,
}

impl FormatModelRegistry {
    /// Creates an empty [`FormatModelRegistry`] with no registered models.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the process-wide registry used by default by tables and writers.
    pub fn default_registry() -> &'static Self {
        &DEFAULT_REGISTRY
    }

    /// Registers a [`FormatModel`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::DataInvalid`] if a model is already registered for
    /// `(model.format(), TypeId::of::<D>())`.
    pub fn register<D, S>(&self, model: Arc<dyn FormatModel<Data = D, Schema = S>>) -> Result<()>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        let format = model.format();
        let supports_native_scan = model.supports_native_scan();
        let key = (format, TypeId::of::<D>());
        let mut guard = self
            .models
            .write()
            .expect("FormatModelRegistry lock poisoned");
        if let Some(existing) = guard.get(&key) {
            return Err(invalid_data!(
                "Cannot register format model for format={format} data_type={}: \
                 already registered with schema_type={}",
                type_name::<D>(),
                existing.schema_type_name
            ));
        }
        guard.insert(key, RegisteredModel {
            data_type_name: type_name::<D>(),
            schema_type_id: TypeId::of::<S>(),
            schema_type_name: type_name::<S>(),
            supports_native_scan,
            model: Arc::new(model),
        });
        Ok(())
    }

    /// Looks up the [`FormatModel`] registered for `format` and `D`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::FeatureUnsupported`] if no model is registered for `(format, D)`,
    /// or [`ErrorKind::DataInvalid`] if the registered model expects a different engine schema `S`.
    pub fn model<D, S>(
        &self,
        format: DataFileFormat,
    ) -> Result<Arc<dyn FormatModel<Data = D, Schema = S>>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        let key = (format, TypeId::of::<D>());
        let guard = self
            .models
            .read()
            .expect("FormatModelRegistry lock poisoned");
        let entry = guard.get(&key).ok_or_else(|| {
            Error::new(
                ErrorKind::FeatureUnsupported,
                format!(
                    "Format model is not registered for format={format} and data_type={}",
                    type_name::<D>()
                ),
            )
        })?;
        if entry.schema_type_id != TypeId::of::<S>() {
            return Err(invalid_data!(
                "Format model for format={format} and data_type={} expects schema_type={}, got {}",
                entry.data_type_name,
                entry.schema_type_name,
                type_name::<S>()
            ));
        }
        entry
            .model
            .downcast_ref::<Arc<dyn FormatModel<Data = D, Schema = S>>>()
            .cloned()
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

    /// Creates a [`ReadBuilder`] for `format` and `input_file`.
    pub fn read_builder<D, S>(
        &self,
        format: DataFileFormat,
        input_file: InputFile,
    ) -> Result<ReadBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        Ok(self.model::<D, S>(format)?.read_builder(input_file))
    }

    /// Creates a physical [`ModelWriteBuilder`] for `format` and `output_file`.
    pub fn write_builder<D, S>(
        &self,
        format: DataFileFormat,
        output_file: OutputFile,
    ) -> Result<ModelWriteBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        Ok(self.model::<D, S>(format)?.write_builder(output_file))
    }

    /// Creates a [`DataWriteBuilder`] for writing a [`DataFile`](crate::spec::DataFile) in `format`.
    pub fn data_write_builder<D, S>(
        &self,
        format: DataFileFormat,
        output_file: OutputFile,
    ) -> Result<DataWriteBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        Ok(DataWriteBuilder::new(
            self.write_builder::<D, S>(format, output_file)?,
        ))
    }

    /// Creates an [`EqualityDeleteWriteBuilder`] for writing an equality delete file in `format`.
    pub fn equality_delete_write_builder<D, S>(
        &self,
        format: DataFileFormat,
        output_file: OutputFile,
    ) -> Result<EqualityDeleteWriteBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        Ok(EqualityDeleteWriteBuilder::new(
            self.write_builder::<D, S>(format, output_file)?,
        ))
    }

    /// Creates a [`PositionDeleteWriteBuilder`] for writing a position delete file in `format`.
    pub fn position_delete_write_builder<D, S>(
        &self,
        format: DataFileFormat,
        output_file: OutputFile,
    ) -> Result<PositionDeleteWriteBuilder<D, S>>
    where
        D: Send + 'static,
        S: Send + Sync + 'static,
    {
        Ok(PositionDeleteWriteBuilder::new(
            self.write_builder::<D, S>(format, output_file)?,
        ))
    }

    pub(crate) fn use_native_parquet_scan(&self) -> bool {
        self.models
            .read()
            .expect("FormatModelRegistry lock poisoned")
            .get(&(DataFileFormat::Parquet, TypeId::of::<RecordBatch>()))
            .is_none_or(|entry| {
                entry.schema_type_id == TypeId::of::<ArrowSchemaRef>() && entry.supports_native_scan
            })
    }
}

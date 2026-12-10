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

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef as ArrowSchemaRef;

use super::{FileWriter, FileWriterBuilder};
use crate::Result;
use crate::encryption::EncryptionManager;
use crate::formats::dynamic::DynFileAppender;
use crate::formats::{FormatModelRegistry, ModelWriteBuilder};
use crate::io::OutputFile;
use crate::spec::{DataContentType, DataFileBuilder, DataFileFormat, SchemaRef};
use crate::writer::CurrentFileStatus;

/// [`FileWriterBuilder`] adapter backed by a [`FormatModelRegistry`] for Arrow [`RecordBatch`] writes.
#[derive(Clone, Debug)]
pub struct FormatFileWriterBuilder {
    registry: FormatModelRegistry,
    format: DataFileFormat,
    schema: SchemaRef,
    engine_schema: Option<ArrowSchemaRef>,
    content: DataContentType,
    properties: HashMap<String, String>,
    metadata: HashMap<String, String>,
    encryption_manager: Option<Arc<EncryptionManager>>,
    overwrite: bool,
}

impl FormatFileWriterBuilder {
    /// Creates a new [`FormatFileWriterBuilder`] using the default [`FormatModelRegistry`].
    pub fn new(format: DataFileFormat, schema: SchemaRef) -> Self {
        Self {
            registry: FormatModelRegistry::default_registry().clone(),
            format,
            schema,
            engine_schema: None,
            content: DataContentType::Data,
            properties: HashMap::new(),
            metadata: HashMap::new(),
            encryption_manager: None,
            overwrite: false,
        }
    }

    /// Overrides the [`FormatModelRegistry`] used to create writers.
    pub fn with_registry(mut self, registry: FormatModelRegistry) -> Self {
        self.registry = registry;
        self
    }

    /// Sets the Arrow schema accepted by the writer.
    pub fn with_engine_schema(mut self, engine_schema: ArrowSchemaRef) -> Self {
        self.engine_schema = Some(engine_schema);
        self
    }

    /// Sets the content type written by each file.
    pub fn with_content(mut self, content: DataContentType) -> Self {
        self.content = content;
        self
    }

    /// Sets a writer configuration property.
    pub fn with_property(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.properties.insert(key.into(), value.into());
        self
    }

    /// Sets multiple writer configuration properties.
    pub fn with_properties<I, K, V>(mut self, properties: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        for (k, v) in properties {
            self.properties.insert(k.into(), v.into());
        }
        self
    }

    /// Sets a file-level metadata entry.
    pub fn with_meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Sets the [`EncryptionManager`] used to generate per-file encryption keys.
    pub fn with_encryption_manager(mut self, encryption_manager: Arc<EncryptionManager>) -> Self {
        self.encryption_manager = Some(encryption_manager);
        self
    }

    /// Allows overwriting target files if they already exist.
    pub fn with_overwrite(mut self, overwrite: bool) -> Self {
        self.overwrite = overwrite;
        self
    }
}

impl FileWriterBuilder for FormatFileWriterBuilder {
    type R = FormatFileWriter;

    async fn build(&self, output_file: OutputFile) -> Result<Self::R> {
        let location = output_file.location().to_string();
        let mut builder = self
            .registry
            .write_builder::<RecordBatch, ArrowSchemaRef>(self.format, output_file)?
            .schema(self.schema.clone())
            .content(self.content)
            .set_all(
                self.properties
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.as_str())),
            )
            .meta_all(self.metadata.iter().map(|(k, v)| (k.as_str(), v.as_str())));
        if let Some(engine_schema) = &self.engine_schema {
            builder = builder.engine_schema(engine_schema.clone());
        }
        if let Some(encryption_manager) = &self.encryption_manager {
            builder = builder.key_metadata(encryption_manager.generate_key_metadata());
        }
        if self.overwrite {
            builder = builder.overwrite();
        }
        Ok(FormatFileWriter {
            location,
            pending_builder: Some(builder),
            appender: None,
        })
    }
}

/// [`FileWriter`] created by [`FormatFileWriterBuilder`].
pub struct FormatFileWriter {
    location: String,
    pending_builder: Option<ModelWriteBuilder<RecordBatch, ArrowSchemaRef>>,
    appender: Option<Box<dyn DynFileAppender<Data = RecordBatch>>>,
}

impl fmt::Debug for FormatFileWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FormatFileWriter")
            .field("location", &self.location)
            .finish_non_exhaustive()
    }
}

impl FileWriter for FormatFileWriter {
    async fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        if self.appender.is_none()
            && let Some(builder) = self.pending_builder.take()
        {
            self.appender = Some(builder.build().await?);
        }
        if let Some(appender) = self.appender.as_mut() {
            appender.write(batch).await
        } else {
            Ok(())
        }
    }

    async fn close(mut self) -> Result<Vec<DataFileBuilder>> {
        match self.appender.take() {
            Some(appender) if appender.current_row_num() > 0 => Ok(vec![appender.close().await?]),
            _ => Ok(vec![]),
        }
    }
}

impl CurrentFileStatus for FormatFileWriter {
    fn current_file_path(&self) -> String {
        self.location.clone()
    }

    fn current_row_num(&self) -> usize {
        self.appender.as_ref().map_or(0, |a| a.current_row_num())
    }

    fn current_written_size(&self) -> usize {
        self.appender
            .as_ref()
            .map_or(0, |a| a.current_written_size())
    }
}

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

use std::future::Future;

use super::{DataWriter, EqualityDeleteWriter, PositionDeleteWriter};
use crate::Result;
use crate::spec::DataFile;

/// Writes records or batches to a sequence of files with an approximate size target.
///
/// Create one with [`DataWriter::rolling`], [`EqualityDeleteWriter::rolling`], or
/// [`PositionDeleteWriter::rolling`]. The factory opens a single-file writer on
/// demand. Use the same partition and content settings, a distinct output path,
/// and fresh encryption material for each file.
pub struct RollingFileAppender<W, F> {
    target_bytes: usize,
    open: F,
    current: Option<W>,
    files: Vec<DataFile>,
}

macro_rules! impl_rolling {
    ($writer:ident) => {
        impl<D: Send + 'static> $writer<D> {
            /// Creates a [`RollingFileAppender`] that calls `open` for each new file.
            pub fn rolling<F, Fut>(target_bytes: usize, open: F) -> RollingFileAppender<Self, F>
            where
                F: FnMut() -> Fut,
                Fut: Future<Output = Result<Self>>,
            {
                RollingFileAppender {
                    target_bytes,
                    open,
                    current: None,
                    files: Vec::new(),
                }
            }
        }

        impl<D, F, Fut> RollingFileAppender<$writer<D>, F>
        where
            D: Send + 'static,
            F: FnMut() -> Fut,
            Fut: Future<Output = Result<$writer<D>>>,
        {
            /// Appends one whole record or batch, closing the file if it reaches the target.
            pub async fn write(&mut self, data: &D) -> Result<()> {
                let writer = match &mut self.current {
                    Some(writer) => writer,
                    None => self.current.insert((self.open)().await?),
                };
                writer.write(data).await?;
                if writer.current_written_size() >= self.target_bytes {
                    self.close_current().await?;
                }
                Ok(())
            }

            async fn close_current(&mut self) -> Result<()> {
                if let Some(writer) = self.current.take() {
                    self.files.push(writer.close().await?);
                }
                Ok(())
            }

            /// Finishes the last file and returns all files in creation order, or none if unused.
            pub async fn close(mut self) -> Result<Vec<DataFile>> {
                self.close_current().await?;
                Ok(self.files)
            }
        }
    };
}

impl_rolling!(DataWriter);
impl_rolling!(EqualityDeleteWriter);
impl_rolling!(PositionDeleteWriter);

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::DataWriter;
    use crate::formats::FormatModelRegistry;
    use crate::formats::test_utils::{CustomEngineSchema, CustomFormatModel, CustomRow};
    use crate::io::FileIO;
    use crate::spec::{DataFileFormat, Schema};
    use crate::{Error, ErrorKind, Result};

    #[tokio::test]
    async fn opens_the_next_file_only_after_reaching_the_target() -> Result<()> {
        let registry = FormatModelRegistry::new();
        registry.register(CustomFormatModel)?;
        let file_io = FileIO::new_with_memory();
        let path = "memory:///data.orc";
        let mut output = Some(file_io.new_output(path)?);
        let mut appender = DataWriter::rolling(16, || {
            let output = output.take();
            let registry = &registry;
            async move {
                let output =
                    output.ok_or_else(|| Error::new(ErrorKind::Unexpected, "no more paths"))?;
                registry
                    .data_write_builder::<CustomRow, CustomEngineSchema>(
                        DataFileFormat::Orc,
                        output,
                    )?
                    .schema(Arc::new(Schema::builder().build()?))
                    .build()
                    .await
            }
        });

        appender.write(&CustomRow(10)).await?;
        assert!(!file_io.exists(path).await?);
        appender.write(&CustomRow(20)).await?;
        assert_eq!(file_io.new_input(path)?.read().await?, "10\n20");
        let err = appender.write(&CustomRow(30)).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unexpected);
        Ok(())
    }
}

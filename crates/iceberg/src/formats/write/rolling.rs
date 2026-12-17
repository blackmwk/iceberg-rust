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

use super::FileAppender;
use crate::Result;

/// Appends whole records or batches to a sequence of files with an approximate size target.
///
/// [`FileAppender::rolling`] calls the factory on the first write to each file.
/// Use the same partition and content settings, a distinct output path, and
/// fresh encryption material for each file.
pub struct RollingFileAppender<W: FileAppender, F> {
    open: F,
    state: RollingFiles<W>,
}

pub(super) struct RollingFiles<W: FileAppender> {
    target_bytes: usize,
    current: Option<W>,
    files: Vec<W::Output>,
}

impl<W: FileAppender, F> RollingFileAppender<W, F> {
    pub(super) fn new(target_bytes: usize, open: F) -> Self {
        Self {
            open,
            state: RollingFiles::new(target_bytes),
        }
    }
}

impl<W: FileAppender> RollingFiles<W> {
    pub(super) fn new(target_bytes: usize) -> Self {
        Self {
            target_bytes,
            current: None,
            files: Vec::new(),
        }
    }

    pub(super) async fn write<F, Fut>(&mut self, data: &W::Data, open: F) -> Result<()>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<W>>,
    {
        let writer = match &mut self.current {
            Some(writer) => writer,
            None => self.current.insert(open().await?),
        };
        writer.write(data).await?;
        if writer.current_written_size() >= self.target_bytes {
            self.close_current().await?;
        }
        Ok(())
    }

    pub(super) async fn close(mut self) -> Result<Vec<W::Output>> {
        self.close_current().await?;
        Ok(self.files)
    }

    async fn close_current(&mut self) -> Result<()> {
        if let Some(writer) = self.current.take() {
            self.files.push(writer.close().await?);
        }
        Ok(())
    }
}

impl<W, F, Fut> FileAppender for RollingFileAppender<W, F>
where
    W: FileAppender,
    W::Data: Sync,
    F: FnMut() -> Fut + Send,
    Fut: Future<Output = Result<W>> + Send,
{
    type Data = W::Data;
    type Output = Vec<W::Output>;

    async fn write(&mut self, data: &Self::Data) -> Result<()> {
        self.state.write(data, &mut self.open).await
    }

    fn current_row_num(&self) -> usize {
        self.state
            .current
            .as_ref()
            .map_or(0, FileAppender::current_row_num)
    }

    fn current_written_size(&self) -> usize {
        self.state
            .current
            .as_ref()
            .map_or(0, FileAppender::current_written_size)
    }

    /// Returns completed files in creation order, including the last partial file.
    async fn close(self) -> Result<Self::Output> {
        self.state.close().await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::FileAppender;
    use crate::formats::test_utils::{CustomEngineSchema, CustomFormatModel, CustomRow};
    use crate::formats::{DataFileAppender, FormatModelRegistry};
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
        let mut appender = DataFileAppender::rolling(16, || {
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

        assert_eq!(
            (appender.current_row_num(), appender.current_written_size()),
            (0, 0)
        );
        appender.write(&CustomRow(10)).await?;
        assert_eq!(
            (appender.current_row_num(), appender.current_written_size()),
            (1, 8)
        );
        assert!(!file_io.exists(path).await?);
        appender.write(&CustomRow(20)).await?;
        assert_eq!(
            (appender.current_row_num(), appender.current_written_size()),
            (0, 0)
        );
        assert_eq!(file_io.new_input(path)?.read().await?, "10\n20");
        let err = appender.write(&CustomRow(30)).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unexpected);
        Ok(())
    }
}

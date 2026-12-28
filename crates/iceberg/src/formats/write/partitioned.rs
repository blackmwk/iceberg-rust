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

use std::collections::{HashMap, HashSet};

use super::content::{ContentWriter, ContentWriterBuilder};
use crate::spec::{DataFile, PartitionKey, Struct};
use crate::{Error, ErrorKind, Result};

/// Routes each record or batch to the partition supplied by the caller.
pub trait PartitionedWriter: Send {
    /// The engine's record or batch type.
    type Data: Send + 'static;

    /// Writes input belonging to one partition.
    fn write<'a>(
        &'a mut self,
        partition: &'a PartitionKey,
        data: &'a Self::Data,
    ) -> impl Future<Output = Result<()>> + Send;

    /// Finishes the active partitions and returns all completed files.
    /// On failure, attempt to abort all remaining active writes.
    fn close(self) -> impl Future<Output = Result<Vec<DataFile>>> + Send;

    /// Aborts every active partition, even if an earlier abort fails.
    /// Files already closed by rolling or partition changes belong to the write attempt.
    fn abort(self) -> impl Future<Output = Result<()>> + Send;
}

/// Accepts interleaved input by keeping one content writer per partition.
pub struct FanoutWriter<B: ContentWriterBuilder> {
    builder: B,
    writers: HashMap<i32, HashMap<Struct, B::Writer>>,
}

impl<B: ContentWriterBuilder> FanoutWriter<B> {
    /// Creates a fanout writer that opens partitions on demand.
    pub fn new(builder: B) -> Self {
        Self {
            builder,
            writers: HashMap::new(),
        }
    }
}

impl<B: ContentWriterBuilder> PartitionedWriter for FanoutWriter<B>
where <B::Writer as ContentWriter>::Data: Sync
{
    type Data = <B::Writer as ContentWriter>::Data;

    async fn write(&mut self, key: &PartitionKey, data: &Self::Data) -> Result<()> {
        let writers = self.writers.entry(key.spec().spec_id()).or_default();
        if let Some(writer) = writers.get_mut(key.data()) {
            return writer.write(data).await;
        }
        let writer = self.builder.build(Some(key.clone())).await?;
        writers
            .entry(key.data().clone())
            .or_insert(writer)
            .write(data)
            .await
    }

    async fn close(self) -> Result<Vec<DataFile>> {
        let mut files = Vec::new();
        let mut writers = self.writers.into_values().flat_map(HashMap::into_values);
        while let Some(writer) = writers.next() {
            match writer.close().await {
                Ok(completed) => files.extend(completed),
                Err(err) => {
                    if let Err(cleanup) = abort_all(writers).await {
                        tracing::warn!("Failed to abort remaining partitions: {cleanup}");
                    }
                    return Err(err);
                }
            }
        }
        Ok(files)
    }

    async fn abort(self) -> Result<()> {
        abort_all(self.writers.into_values().flat_map(HashMap::into_values)).await
    }
}

async fn abort_all<W: ContentWriter>(writers: impl Iterator<Item = W>) -> Result<()> {
    let mut result = Ok(());
    for writer in writers {
        // Always await each abort, retaining the first failure.
        result = result.and(writer.abort().await);
    }
    result
}

/// Writes grouped input one partition at a time and rejects a return to a closed partition.
pub struct ClusteredWriter<B: ContentWriterBuilder> {
    builder: B,
    current: Option<((i32, Struct), B::Writer)>,
    closed: HashSet<(i32, Struct)>,
    files: Vec<DataFile>,
}

impl<B: ContentWriterBuilder> ClusteredWriter<B> {
    /// Creates a clustered writer that opens the first partition on demand.
    pub fn new(builder: B) -> Self {
        Self {
            builder,
            current: None,
            closed: HashSet::new(),
            files: Vec::new(),
        }
    }

    async fn close_current(&mut self) -> Result<()> {
        if let Some((partition, writer)) = self.current.take() {
            self.files.extend(writer.close().await?);
            self.closed.insert(partition);
        }
        Ok(())
    }
}

impl<B: ContentWriterBuilder> PartitionedWriter for ClusteredWriter<B>
where <B::Writer as ContentWriter>::Data: Sync
{
    type Data = <B::Writer as ContentWriter>::Data;

    async fn write(&mut self, key: &PartitionKey, data: &Self::Data) -> Result<()> {
        let spec_id = key.spec().spec_id();
        if let Some(((id, values), writer)) = &mut self.current
            && *id == spec_id
            && values == key.data()
        {
            return writer.write(data).await;
        }
        let partition = (spec_id, key.data().clone());
        if self.closed.contains(&partition) {
            return Err(Error::new(
                ErrorKind::DataInvalid,
                "Cannot return to a closed partition in a clustered write",
            ));
        }
        self.close_current().await?;
        let writer = self.builder.build(Some(key.clone())).await?;
        let (_, writer) = self.current.insert((partition, writer));
        writer.write(data).await
    }

    async fn close(mut self) -> Result<Vec<DataFile>> {
        self.close_current().await?;
        Ok(self.files)
    }

    async fn abort(self) -> Result<()> {
        if let Some((_, writer)) = self.current {
            writer.abort().await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::spec::{DataContentType, DataFileBuilder, DataFileFormat, PartitionSpec, Schema};

    struct CountingBuilder;

    struct CountingWriter {
        spec: i32,
        rows: u64,
    }

    impl ContentWriterBuilder for CountingBuilder {
        type Writer = CountingWriter;

        async fn build(&self, key: Option<PartitionKey>) -> Result<CountingWriter> {
            let spec = key.unwrap().spec().spec_id();
            if spec == 0 {
                return Err(Error::new(
                    ErrorKind::FeatureUnsupported,
                    "Unsupported spec",
                ));
            }
            Ok(CountingWriter { spec, rows: 0 })
        }
    }

    impl ContentWriter for CountingWriter {
        type Data = u64;

        async fn write(&mut self, rows: &u64) -> Result<()> {
            self.rows += rows;
            Ok(())
        }

        async fn abort(self) -> Result<()> {
            Ok(())
        }

        async fn close(self) -> Result<Vec<DataFile>> {
            Ok(vec![
                DataFileBuilder::default()
                    .content(DataContentType::Data)
                    .file_path(format!("memory:///{}.orc", self.spec))
                    .file_format(DataFileFormat::Orc)
                    .partition_spec_id(self.spec)
                    .partition(Struct::empty())
                    .record_count(self.rows)
                    .file_size_in_bytes(self.rows)
                    .build()
                    .unwrap(),
            ])
        }
    }

    #[tokio::test]
    async fn fanout_cleans_up_every_partition_even_on_failure() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone, Default)]
        struct FailingWriter(Arc<AtomicUsize>);

        impl ContentWriterBuilder for FailingWriter {
            type Writer = Self;

            async fn build(&self, _: Option<PartitionKey>) -> Result<Self> {
                Ok(self.clone())
            }
        }

        impl ContentWriter for FailingWriter {
            type Data = ();

            async fn write(&mut self, _: &()) -> Result<()> {
                Ok(())
            }

            async fn close(self) -> Result<Vec<DataFile>> {
                Err(Error::new(ErrorKind::Unexpected, "close failed"))
            }

            async fn abort(self) -> Result<()> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Err(Error::new(ErrorKind::Unexpected, "abort failed"))
            }
        }

        for close in [false, true] {
            let builder = FailingWriter::default();
            let mut writer = FanoutWriter::new(builder.clone());
            for id in 1..=3 {
                writer.write(&key(id), &()).await?;
            }
            let (err, expected, count) = if close {
                (writer.close().await.unwrap_err(), "close failed", 2)
            } else {
                (writer.abort().await.unwrap_err(), "abort failed", 3)
            };
            assert_eq!(
                (err.message(), builder.0.load(Ordering::Relaxed)),
                (expected, count)
            );
        }
        Ok(())
    }

    fn key(spec_id: i32) -> PartitionKey {
        let schema = Arc::new(Schema::builder().build().unwrap());
        let spec = PartitionSpec::builder(schema.clone())
            .with_spec_id(spec_id)
            .build()
            .unwrap();
        PartitionKey::new(spec, schema, Struct::empty())
    }

    fn counts(files: Vec<DataFile>) -> Vec<(i32, u64)> {
        let mut counts: Vec<_> = files
            .into_iter()
            .map(|f| (f.partition_spec_id, f.record_count()))
            .collect();
        counts.sort_unstable();
        counts
    }

    #[tokio::test]
    async fn fanout_reuses_a_writer_only_within_the_same_spec() -> Result<()> {
        let mut writer = FanoutWriter::new(CountingBuilder);
        writer.write(&key(1), &2).await?;
        writer.write(&key(2), &3).await?;
        writer.write(&key(1), &5).await?;
        assert_eq!(counts(writer.close().await?), [(1, 7), (2, 3)]);
        Ok(())
    }

    #[tokio::test]
    async fn clustered_rejects_closed_partitions_and_keeps_the_active_one() -> Result<()> {
        let mut writer = ClusteredWriter::new(CountingBuilder);
        writer.write(&key(1), &2).await?;
        writer.write(&key(2), &3).await?;
        let err = writer.write(&key(1), &5).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DataInvalid);
        writer.write(&key(2), &7).await?;
        assert_eq!(counts(writer.close().await?), [(1, 2), (2, 10)]);
        Ok(())
    }

    async fn failed_build<W: PartitionedWriter<Data = u64>>(mut writer: W) -> Result<()> {
        let err = writer.write(&key(0), &1).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::FeatureUnsupported);
        assert!(writer.close().await?.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn partition_writers_propagate_builder_errors() -> Result<()> {
        failed_build(FanoutWriter::new(CountingBuilder)).await?;
        failed_build(ClusteredWriter::new(CountingBuilder)).await
    }
}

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

use std::collections::BTreeMap;
use std::io::Write;

use arrow_avro::compression::{CODEC_METADATA_KEY, CompressionCodec as AvroCompressionCodec};
use arrow_avro::errors::AvroError;
use arrow_avro::schema::SCHEMA_METADATA_KEY;
use arrow_avro::writer::format::AvroFormat;
use arrow_schema::Schema as ArrowSchema;
use bytes::Bytes;
use iceberg::{Error, ErrorKind, Result};
use rand::RngCore;

const OCF_MAGIC: &[u8; 4] = b"Obj\x01";
const OCF_SYNC_SIZE: usize = 16;
pub(super) const OCF_META_PREFIX: &str = "__iceberg.ocf.meta.";

fn read_zigzag_i64(bytes: &[u8], offset: &mut usize) -> Result<i64> {
    let mut shift = 0u32;
    let mut acc = 0u64;
    loop {
        if *offset >= bytes.len() {
            return Err(Error::new(
                ErrorKind::DataInvalid,
                "Unexpected EOF reading Avro varint",
            ));
        }
        let b = bytes[*offset];
        *offset += 1;
        acc |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            let signed = ((acc >> 1) as i64) ^ -((acc & 1) as i64);
            return Ok(signed);
        }
        shift += 7;
        if shift > 63 {
            return Err(Error::new(ErrorKind::DataInvalid, "Avro varint overflow"));
        }
    }
}

fn skip_len_prefixed_bytes(bytes: &[u8], offset: &mut usize) -> Result<()> {
    let len = read_zigzag_i64(bytes, offset)?;
    let len = usize::try_from(len).map_err(|_| {
        Error::new(
            ErrorKind::DataInvalid,
            format!("Negative Avro byte length {len}"),
        )
    })?;
    *offset = offset
        .checked_add(len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| {
            Error::new(
                ErrorKind::DataInvalid,
                "Avro metadata entry exceeds file length",
            )
        })?;
    Ok(())
}

/// Parses an OCF file's header end offset and slices the blocks whose preceding
/// 16-byte sync marker starts within `[start, start + length)`, returning the
/// reconstructed OCF bytes and the exact starting row offset of the slice.
pub(super) fn slice_ocf_by_byte_range(
    bytes: &[u8],
    start: u64,
    length: u64,
) -> Result<(Bytes, i64)> {
    if bytes.len() < OCF_MAGIC.len() + 1 + OCF_SYNC_SIZE || &bytes[..4] != OCF_MAGIC {
        return Err(Error::new(
            ErrorKind::DataInvalid,
            "Invalid Avro OCF header magic",
        ));
    }
    let mut offset = 4usize;
    loop {
        let count = read_zigzag_i64(bytes, &mut offset)?;
        if count == 0 {
            break;
        }
        let entries = if count < 0 {
            let _byte_size = read_zigzag_i64(bytes, &mut offset)?;
            count
                .checked_neg()
                .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Invalid Avro map block count"))?
        } else {
            count
        };
        for _ in 0..entries {
            skip_len_prefixed_bytes(bytes, &mut offset)?;
            skip_len_prefixed_bytes(bytes, &mut offset)?;
        }
    }

    let header_sync_pos = offset;
    let header_end = offset
        .checked_add(OCF_SYNC_SIZE)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Truncated Avro OCF sync marker"))?;
    let sync_marker = &bytes[header_sync_pos..header_end];

    let end = start.saturating_add(length);
    let mut pos = header_end;
    let mut current_sync_pos = header_sync_pos as u64;
    let mut skipped_rows = 0i64;
    let mut slice_start: Option<usize> = None;
    let mut slice_end: usize = header_end;

    while pos < bytes.len() {
        let block_start = pos;
        let block_rows = read_zigzag_i64(bytes, &mut pos)?;
        let block_byte_size = read_zigzag_i64(bytes, &mut pos)?;
        let block_byte_size = usize::try_from(block_byte_size)
            .map_err(|_| Error::new(ErrorKind::DataInvalid, "Negative Avro block byte size"))?;
        let sync_start = pos
            .checked_add(block_byte_size)
            .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Avro block size overflow"))?;
        let block_end = sync_start
            .checked_add(OCF_SYNC_SIZE)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| Error::new(ErrorKind::DataInvalid, "Truncated Avro OCF data block"))?;
        if &bytes[sync_start..block_end] != sync_marker {
            return Err(Error::new(
                ErrorKind::DataInvalid,
                "Invalid Avro OCF block sync marker",
            ));
        }

        if current_sync_pos < start {
            skipped_rows += block_rows;
        } else if current_sync_pos < end {
            if slice_start.is_none() {
                slice_start = Some(block_start);
            }
            slice_end = block_end;
        } else {
            break;
        }

        current_sync_pos = sync_start as u64;
        pos = block_end;
    }

    let mut out =
        Vec::with_capacity(header_end + slice_start.map_or(0, |s| slice_end.saturating_sub(s)));
    out.extend_from_slice(&bytes[..header_end]);
    if let Some(s) = slice_start {
        out.extend_from_slice(&bytes[s..slice_end]);
    }
    Ok((Bytes::from(out), skipped_rows))
}

#[derive(Debug, Default)]
pub(super) struct IcebergAvroOcfFormat {
    sync_marker: [u8; OCF_SYNC_SIZE],
}

fn write_avro_long<W: Write>(writer: &mut W, value: i64) -> std::result::Result<(), AvroError> {
    let mut zz = ((value << 1) ^ (value >> 63)) as u64;
    let mut buf = [0u8; 10];
    let mut i = 0;
    while (zz & !0x7F) != 0 {
        buf[i] = ((zz & 0x7F) as u8) | 0x80;
        i += 1;
        zz >>= 7;
    }
    buf[i] = (zz & 0x7F) as u8;
    writer.write_all(&buf[..=i])?;
    Ok(())
}

fn write_avro_bytes<W: Write>(writer: &mut W, bytes: &[u8]) -> std::result::Result<(), AvroError> {
    write_avro_long(writer, bytes.len() as i64)?;
    writer.write_all(bytes)?;
    Ok(())
}

impl AvroFormat for IcebergAvroOcfFormat {
    const NEEDS_PREFIX: bool = false;

    fn start_stream<W: Write>(
        &mut self,
        writer: &mut W,
        schema: &ArrowSchema,
        compression: Option<AvroCompressionCodec>,
    ) -> std::result::Result<(), AvroError> {
        rand::rng().fill_bytes(&mut self.sync_marker);
        let avro_schema_json = schema.metadata().get(SCHEMA_METADATA_KEY).ok_or_else(|| {
            AvroError::SchemaError("Missing avro.schema in IcebergAvroOcfFormat".to_string())
        })?;
        let codec_str = match compression {
            Some(AvroCompressionCodec::Deflate) => "deflate",
            Some(AvroCompressionCodec::Snappy) => "snappy",
            Some(AvroCompressionCodec::ZStandard) => "zstandard",
            Some(AvroCompressionCodec::Bzip2) => "bzip2",
            Some(AvroCompressionCodec::Xz) => "xz",
            None => "null",
        };
        let mut extra_meta = BTreeMap::new();
        for (k, v) in schema.metadata() {
            if let Some(meta_key) = k.strip_prefix(OCF_META_PREFIX) {
                extra_meta.insert(meta_key, v.as_bytes());
            }
        }

        writer.write_all(OCF_MAGIC)?;
        write_avro_long(writer, 2 + extra_meta.len() as i64)?;
        write_avro_bytes(writer, SCHEMA_METADATA_KEY.as_bytes())?;
        write_avro_bytes(writer, avro_schema_json.as_bytes())?;
        write_avro_bytes(writer, CODEC_METADATA_KEY.as_bytes())?;
        write_avro_bytes(writer, codec_str.as_bytes())?;
        for (k, v) in extra_meta {
            write_avro_bytes(writer, k.as_bytes())?;
            write_avro_bytes(writer, v)?;
        }
        write_avro_long(writer, 0)?;
        writer.write_all(&self.sync_marker)?;
        Ok(())
    }

    fn sync_marker(&self) -> Option<&[u8; OCF_SYNC_SIZE]> {
        Some(&self.sync_marker)
    }
}

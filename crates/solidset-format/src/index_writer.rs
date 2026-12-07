use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use bytemuck::Pod;
use hashbrown::HashMap;

use crate::error::{FormatError, Result};
use crate::spec::*;

#[derive(Debug, Clone)]
pub enum ColumnValues {
    Str(Vec<String>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    Bool(Vec<bool>),
}

/// Builder that constructs a compact, 8-byte-aligned, zero-copy `meta.sidx` index file.
pub struct IndexBuilder {
    dataset_uuid: [u8; 16],
    total_uncompressed_bytes: u64,
    total_compressed_bytes: u64,
    shards: Vec<ShardEntry>,
    records: Vec<RecordEntry>,
    streams: Vec<StreamEntry>,
    uniform_chunks: Vec<u32>,
    var_chunks: Vec<VarChunkEntry>,

    string_map: HashMap<String, u32>,
    string_offsets: Vec<u32>,
    string_bytes: Vec<u8>,

    entity_map: HashMap<String, u32>,
    entities: Vec<EntityEntry>,
    entity_blobs: Vec<u8>,

    columns: Vec<(String, ColumnValues)>,
    extra_blobs: Vec<u8>,
    dataset_meta_json: Vec<u8>,
}

impl IndexBuilder {
    pub fn new(dataset_uuid: [u8; 16]) -> Self {
        Self {
            dataset_uuid,
            total_uncompressed_bytes: 0,
            total_compressed_bytes: 0,
            shards: Vec::new(),
            records: Vec::new(),
            streams: Vec::new(),
            uniform_chunks: Vec::new(),
            var_chunks: Vec::new(),
            string_map: HashMap::new(),
            string_offsets: vec![0],
            string_bytes: Vec::new(),
            entity_map: HashMap::new(),
            entities: Vec::new(),
            entity_blobs: Vec::new(),
            columns: Vec::new(),
            extra_blobs: Vec::new(),
            dataset_meta_json: Vec::new(),
        }
    }

    pub fn intern_string(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.string_map.get(s) {
            return id;
        }
        let id = (self.string_offsets.len() - 1) as u32;
        self.string_bytes.extend_from_slice(s.as_bytes());
        self.string_offsets.push(self.string_bytes.len() as u32);
        self.string_map.insert(s.to_owned(), id);
        id
    }

    /// Deduplicates large per-entity metadata (e.g. SoundEx `source_metadata` per `track_id`)
    /// by compressing each unique entity blob once with Zstd.
    pub fn intern_entity(&mut self, key: &str, payload: &[u8]) -> Result<u32> {
        if let Some(&id) = self.entity_map.get(key) {
            return Ok(id);
        }
        let key_str_id = self.intern_string(key);
        let compressed = zstd::bulk::compress(payload, 3)
            .map_err(|e| FormatError::Compression(e.to_string()))?;
        let blob_offset = self.entity_blobs.len() as u32;
        let compressed_len = compressed.len() as u32;
        let uncompressed_len = payload.len() as u32;
        self.entity_blobs.extend_from_slice(&compressed);

        let id = self.entities.len() as u32;
        self.entities.push(EntityEntry {
            key_str_id,
            blob_offset,
            compressed_len,
            uncompressed_len,
        });
        self.entity_map.insert(key.to_owned(), id);
        Ok(id)
    }

    pub fn push_extra_blob(&mut self, data: &[u8]) -> (u32, u32) {
        if data.is_empty() {
            return (0, 0);
        }
        let off = self.extra_blobs.len() as u32;
        self.extra_blobs.extend_from_slice(data);
        (off, data.len() as u32)
    }

    pub fn push_uniform_chunks(&mut self, end_offsets: &[u32]) -> (u32, u32) {
        let first = self.uniform_chunks.len() as u32;
        self.uniform_chunks.extend_from_slice(end_offsets);
        (first, end_offsets.len() as u32)
    }

    pub fn push_var_chunks(&mut self, chunks: &[VarChunkEntry]) -> (u32, u32) {
        let first = self.var_chunks.len() as u32;
        self.var_chunks.extend_from_slice(chunks);
        (first, chunks.len() as u32)
    }

    pub fn push_stream(&mut self, stream: StreamEntry) -> u32 {
        let idx = self.streams.len() as u32;
        self.streams.push(stream);
        idx
    }

    pub fn push_record(&mut self, mut record: RecordEntry) -> u32 {
        let idx = self.records.len() as u32;
        record.record_idx = idx;
        self.records.push(record);
        idx
    }

    pub fn push_shard(&mut self, shard: ShardEntry) {
        self.shards.push(shard);
    }

    pub fn add_byte_totals(&mut self, uncompressed: u64, compressed: u64) {
        self.total_uncompressed_bytes += uncompressed;
        self.total_compressed_bytes += compressed;
    }

    pub fn add_column(&mut self, name: impl Into<String>, values: ColumnValues) -> Result<()> {
        let len = match &values {
            ColumnValues::Str(v) => v.len(),
            ColumnValues::I64(v) => v.len(),
            ColumnValues::F64(v) => v.len(),
            ColumnValues::Bool(v) => v.len(),
        };
        if len != self.records.len() {
            return Err(FormatError::InvalidState(format!(
                "column length {len} != record count {}",
                self.records.len()
            )));
        }
        self.columns.push((name.into(), values));
        Ok(())
    }

    pub fn set_dataset_meta_json(&mut self, json_bytes: Vec<u8>) {
        self.dataset_meta_json = json_bytes;
    }

    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    pub fn stream_count(&self) -> usize {
        self.streams.len()
    }

    pub fn write_to_file(mut self, path: impl AsRef<Path>) -> Result<()> {
        // Materialize columns (interning any strings before freezing string tables).
        let mut col_descs = Vec::with_capacity(self.columns.len());
        let mut col_data = Vec::new();
        let columns = std::mem::take(&mut self.columns);
        for (name, values) in columns {
            let name_str_id = self.intern_string(&name);
            // Align each column start to 8 bytes for zero-copy cast.
            while !col_data.len().is_multiple_of(8) {
                col_data.push(0);
            }
            let data_offset = col_data.len() as u64;
            let col_type = match values {
                ColumnValues::Str(vs) => {
                    for s in vs {
                        let sid = self.intern_string(&s);
                        col_data.extend_from_slice(&sid.to_le_bytes());
                    }
                    ColumnType::StrDict
                }
                ColumnValues::I64(vs) => {
                    col_data.extend_from_slice(bytemuck::cast_slice(&vs));
                    ColumnType::I64
                }
                ColumnValues::F64(vs) => {
                    col_data.extend_from_slice(bytemuck::cast_slice(&vs));
                    ColumnType::F64
                }
                ColumnValues::Bool(vs) => {
                    for b in vs {
                        col_data.push(u8::from(b));
                    }
                    ColumnType::Bool
                }
            };
            let data_len = col_data.len() as u64 - data_offset;
            col_descs.push(ColumnDesc {
                data_offset,
                data_len,
                name_str_id,
                col_type: col_type as u8,
                _pad: [0; 3],
            });
        }

        let dataset_meta_compressed = if self.dataset_meta_json.is_empty() {
            Vec::new()
        } else {
            zstd::bulk::compress(&self.dataset_meta_json, 3)
                .map_err(|e| FormatError::Compression(e.to_string()))?
        };

        let header_size = align_up(std::mem::size_of::<IndexHeader>() as u64, 8);
        let mut body = Vec::new();

        fn append_pod_section<T: Pod>(
            body: &mut Vec<u8>,
            header_size: u64,
            slice: &[T],
        ) -> SectionSpan {
            while !(header_size as usize + body.len()).is_multiple_of(8) {
                body.push(0);
            }
            let offset = header_size + body.len() as u64;
            let bytes = bytemuck::cast_slice(slice);
            body.extend_from_slice(bytes);
            SectionSpan {
                offset,
                byte_len: bytes.len() as u64,
                count: slice.len() as u64,
            }
        }

        fn append_raw_section(body: &mut Vec<u8>, header_size: u64, bytes: &[u8]) -> SectionSpan {
            while !(header_size as usize + body.len()).is_multiple_of(8) {
                body.push(0);
            }
            let offset = header_size + body.len() as u64;
            body.extend_from_slice(bytes);
            SectionSpan {
                offset,
                byte_len: bytes.len() as u64,
                count: bytes.len() as u64,
            }
        }

        let shards = append_pod_section(&mut body, header_size, &self.shards);
        let records = append_pod_section(&mut body, header_size, &self.records);
        let streams = append_pod_section(&mut body, header_size, &self.streams);
        let uniform_chunks = append_pod_section(&mut body, header_size, &self.uniform_chunks);
        let var_chunks = append_pod_section(&mut body, header_size, &self.var_chunks);
        let string_offsets = append_pod_section(&mut body, header_size, &self.string_offsets);
        let string_bytes = append_raw_section(&mut body, header_size, &self.string_bytes);
        let entities = append_pod_section(&mut body, header_size, &self.entities);
        let entity_blobs = append_raw_section(&mut body, header_size, &self.entity_blobs);
        let columns = append_pod_section(&mut body, header_size, &col_descs);
        let column_data = append_raw_section(&mut body, header_size, &col_data);
        let extra_blobs = append_raw_section(&mut body, header_size, &self.extra_blobs);
        let dataset_meta = append_raw_section(&mut body, header_size, &dataset_meta_compressed);

        let body_blake3 = *blake3::hash(&body).as_bytes();

        let header = IndexHeader {
            magic: INDEX_MAGIC,
            version: FORMAT_VERSION,
            flags: 0,
            dataset_uuid: self.dataset_uuid,
            body_blake3,
            total_uncompressed_bytes: self.total_uncompressed_bytes,
            total_compressed_bytes: self.total_compressed_bytes,
            shards,
            records,
            streams,
            uniform_chunks,
            var_chunks,
            string_offsets,
            string_bytes,
            entities,
            entity_blobs,
            columns,
            column_data,
            extra_blobs,
            dataset_meta,
        };

        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        let hdr_bytes = bytemuck::bytes_of(&header);
        writer.write_all(hdr_bytes)?;
        let pad = header_size as usize - hdr_bytes.len();
        if pad > 0 {
            writer.write_all(&vec![0u8; pad])?;
        }
        writer.write_all(&body)?;
        writer.flush()?;
        Ok(())
    }
}

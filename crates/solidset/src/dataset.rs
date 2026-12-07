use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;
use solidset_format::{MmapIndex, RecordEntry, Split};
use solidset_io::{AccessHint, IoConfig, ShardOpenSpec, open_storage_engine};
use solidset_pipeline::{
    AudioPairBatch, AudioPairPrefetcher, AudioPairRequest, SolidReader, VideoSlice,
};

use crate::error::{Result, SolidSetError};

#[derive(Debug, Clone)]
pub struct DatasetSummary {
    pub root: PathBuf,
    pub backend_name: String,
    pub records: usize,
    pub streams: usize,
    pub shards: usize,
    pub entities: usize,
    pub train_records: usize,
    pub validation_records: usize,
    pub test_records: usize,
    pub uncompressed_bytes: u64,
    pub compressed_payload_bytes: u64,
    pub shard_disk_bytes: u64,
    pub index_bytes: u64,
    pub compression_ratio: f64,
    pub columns: Vec<String>,
}

/// High-level, thread-safe Rust API for reading and training on a SolidSet dataset.
#[derive(Clone)]
pub struct SolidDataset {
    root: PathBuf,
    reader: Arc<SolidReader>,
    index_bytes: u64,
}

impl SolidDataset {
    /// Opens a SolidSet dataset directory (or direct `meta.sidx` path) with automatic OS-native IO selection.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_config(path, IoConfig::default(), false)
    }

    pub fn open_with_config(
        path: impl AsRef<Path>,
        io_cfg: IoConfig,
        verify_index_checksum: bool,
    ) -> Result<Self> {
        let p = path.as_ref();
        let (root, idx_path) = if p.is_dir() {
            (p.to_path_buf(), p.join("meta.sidx"))
        } else {
            let parent = p
                .parent()
                .ok_or_else(|| SolidSetError::Invalid("invalid index path".into()))?
                .to_path_buf();
            (parent, p.to_path_buf())
        };

        let index_bytes = std::fs::metadata(&idx_path)?.len();
        let index = Arc::new(MmapIndex::open(&idx_path, verify_index_checksum)?);

        let shard_specs: Vec<ShardOpenSpec> = index
            .shards()
            .iter()
            .map(|se| ShardOpenSpec {
                shard_id: se.shard_id,
                path: root.join(index.get_string(se.filename_str_id)),
                file_size: se.file_size,
            })
            .collect();

        let engine = open_storage_engine(&shard_specs, &io_cfg)?;
        let reader = Arc::new(SolidReader::new(index, engine, None));

        Ok(Self {
            root,
            reader,
            index_bytes,
        })
    }

    #[inline]
    pub fn root(&self) -> &Path {
        &self.root
    }

    #[inline]
    pub fn index(&self) -> &MmapIndex {
        self.reader.index()
    }

    #[inline]
    pub fn reader(&self) -> &Arc<SolidReader> {
        &self.reader
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.index().records().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn backend_name(&self) -> &'static str {
        self.reader.backend_name()
    }

    /// Returns global record indices belonging to `split`.
    pub fn split_indices(&self, split: Split) -> Vec<usize> {
        let sp = split as u8;
        self.index()
            .records()
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (r.split == sp).then_some(i))
            .collect()
    }

    pub fn record(&self, idx: usize) -> Option<&RecordEntry> {
        self.index().records().get(idx)
    }

    pub fn summary(&self) -> DatasetSummary {
        let idx = self.index();
        let mut train = 0usize;
        let mut val = 0usize;
        let mut test = 0usize;
        for r in idx.records() {
            match r.split {
                0 => train += 1,
                1 => val += 1,
                2 => test += 1,
                _ => {}
            }
        }
        let shard_disk: u64 = idx.shards().iter().map(|s| s.file_size).sum();
        let uncomp = idx.header().total_uncompressed_bytes;
        let comp = idx.header().total_compressed_bytes;
        let ratio = if shard_disk > 0 {
            uncomp as f64 / (shard_disk + self.index_bytes) as f64
        } else {
            1.0
        };
        DatasetSummary {
            root: self.root.clone(),
            backend_name: self.backend_name().to_owned(),
            records: idx.records().len(),
            streams: idx.streams().len(),
            shards: idx.shards().len(),
            entities: idx.entity_count(),
            train_records: train,
            validation_records: val,
            test_records: test,
            uncompressed_bytes: uncomp,
            compressed_payload_bytes: comp,
            shard_disk_bytes: shard_disk,
            index_bytes: self.index_bytes,
            compression_ratio: ratio,
            columns: idx.column_names().into_iter().map(str::to_owned).collect(),
        }
    }

    pub fn read_audio_f32_slice(
        &self,
        record_idx: usize,
        stream_name: &str,
        unit_start: u64,
        unit_len: u64,
        hint: AccessHint,
    ) -> Result<Vec<f32>> {
        Ok(self
            .reader
            .read_audio_f32_slice(record_idx, stream_name, unit_start, unit_len, hint)?)
    }

    pub fn read_audio_pair_f32(
        &self,
        req: AudioPairRequest,
        hint: AccessHint,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        Ok(self.reader.read_audio_pair_f32(req, hint)?)
    }

    pub fn read_audio_pair_batch_f32(
        &self,
        items: &[AudioPairRequest],
        hint: AccessHint,
    ) -> Result<AudioPairBatch> {
        Ok(self.reader.read_audio_pair_batch_f32(items, hint)?)
    }

    pub fn prefetch_audio_pair_batches(
        &self,
        batches: Vec<Vec<AudioPairRequest>>,
        hint: AccessHint,
        prefetch_depth: usize,
    ) -> AudioPairPrefetcher {
        AudioPairPrefetcher::start(Arc::clone(&self.reader), batches, hint, prefetch_depth)
    }

    pub fn read_video_slice(
        &self,
        record_idx: usize,
        stream_name: &str,
        start_frame: u32,
        frame_count: u32,
        hint: AccessHint,
    ) -> Result<VideoSlice> {
        Ok(self
            .reader
            .read_video_slice(record_idx, stream_name, start_frame, frame_count, hint)?)
    }

    /// Parallel bit-exact lossless verification across `max_records` (or all records if `None`).
    /// Decodes every stream in each checked record and checks its BLAKE3 hash against the
    /// exact original uncompressed source bytes!
    pub fn verify_lossless(&self, max_records: Option<usize>) -> Result<(usize, usize)> {
        let total = self.len();
        let limit = max_records.unwrap_or(total).min(total);
        let idx = self.index();

        let counts: Result<Vec<usize>> = (0..limit)
            .into_par_iter()
            .map(|r_idx| -> Result<usize> {
                let rec = &idx.records()[r_idx];
                let streams = idx.record_streams(rec);
                for st in streams {
                    let name = idx.get_string(st.name_str_id);
                    let ok = self.reader.verify_stream_lossless(r_idx, name)?;
                    if !ok {
                        return Err(SolidSetError::Invalid(format!(
                            "bit-exact BLAKE3 verification failed on record {r_idx} stream '{name}'"
                        )));
                    }
                }
                Ok(streams.len())
            })
            .collect();

        let verified_streams: usize = counts?.into_iter().sum();
        Ok((limit, verified_streams))
    }
}

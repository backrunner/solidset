use std::collections::HashMap;
use std::path::{Path, PathBuf};

use solidset_codec::{
    CompressionProfile, DEFAULT_AUDIO_FRAME_SAMPLES, EncodedFramedAudio, EncodedFramedAudioPair,
    EncodedRawVideo, EncodedVideoGopStream, PairedWavExtra, WavFraming, encode_audio_f32_framed,
    encode_audio_f32_pair_framed, encode_audio_i16_framed, encode_raw_video_u8_gop,
    pack_mp4_video_lossless,
};
use solidset_format::{
    CodecId, ColumnValues, IndexBuilder, Modality, RecordEntry, STREAM_FLAG_DEDUPLICATED,
    STREAM_FLAG_INTERLEAVED, STREAM_FLAG_VAR_CHUNKS, SampleDtype, ShardWriter, Split, StreamEntry,
};

use crate::error::{Result, SolidSetError};

#[derive(Debug, Clone)]
pub struct WriterConfig {
    /// Target maximum byte size per `.sset` shard before rotating (default: 2 GiB).
    pub max_shard_bytes: u64,
    /// Uniform audio sub-frame size in samples per channel (default: 8192).
    pub audio_frame_units: usize,
    /// Lossless compression profile (`Fast`, `Balanced`, `Max`).
    pub profile: CompressionProfile,
    /// Enable BLAKE3 content-level deduplication for identical streams across records.
    pub deduplicate_streams: bool,
    /// Preallocate shards using OS-native `F_PREALLOCATE` / `fallocate`.
    pub preallocate_shards: bool,
}

impl Default for WriterConfig {
    fn default() -> Self {
        Self {
            max_shard_bytes: 2 * 1024 * 1024 * 1024,
            audio_frame_units: DEFAULT_AUDIO_FRAME_SAMPLES,
            profile: CompressionProfile::Balanced,
            deduplicate_streams: true,
            preallocate_shards: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RawVideoSpec {
    pub frame_count: u32,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub gop_size: u32,
}

/// Ready-to-write encoded stream payload (can be encoded on worker threads in parallel!).
#[derive(Debug, Clone)]
pub enum PreparedStream {
    AudioF32 {
        name: String,
        sample_rate: u32,
        channels: u32,
        encoded: EncodedFramedAudio,
    },
    AudioF32Pair {
        name: String,
        sample_rate: u32,
        channels: u32,
        encoded: EncodedFramedAudioPair,
        extra: PairedWavExtra,
    },
    AudioI16 {
        name: String,
        sample_rate: u32,
        channels: u32,
        encoded: EncodedFramedAudio,
    },
    VideoMp4Gop {
        name: String,
        encoded: EncodedVideoGopStream,
    },
    VideoRawU8Gop {
        name: String,
        width: u32,
        height: u32,
        channels: u32,
        fps_num: u32,
        fps_den: u32,
        total_frames: u32,
        encoded: EncodedRawVideo,
    },
}

impl PreparedStream {
    pub fn from_audio_f32(
        name: impl Into<String>,
        samples: &[f32],
        sample_rate: u32,
        channels: u32,
        frame_units: usize,
        profile: CompressionProfile,
    ) -> Result<Self> {
        let encoded = encode_audio_f32_framed(samples, channels, frame_units, profile)?;
        Ok(Self::AudioF32 {
            name: name.into(),
            sample_rate,
            channels,
            encoded,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_audio_f32_pair(
        name: impl Into<String>,
        clean: &[f32],
        degraded: &[f32],
        sample_rate: u32,
        channels: u32,
        frame_units: usize,
        profile: CompressionProfile,
        clean_framing: WavFraming,
        degraded_framing: WavFraming,
    ) -> Result<Self> {
        let encoded =
            encode_audio_f32_pair_framed(clean, degraded, channels, frame_units, profile)?;
        let extra = PairedWavExtra {
            clean_blake3: encoded.clean_blake3,
            degraded_blake3: encoded.degraded_blake3,
            clean_framing,
            degraded_framing,
        };
        Ok(Self::AudioF32Pair {
            name: name.into(),
            sample_rate,
            channels,
            encoded,
            extra,
        })
    }

    pub fn from_audio_i16(
        name: impl Into<String>,
        samples: &[i16],
        sample_rate: u32,
        channels: u32,
        frame_units: usize,
        profile: CompressionProfile,
    ) -> Result<Self> {
        let encoded = encode_audio_i16_framed(samples, channels, frame_units, profile)?;
        Ok(Self::AudioI16 {
            name: name.into(),
            sample_rate,
            channels,
            encoded,
        })
    }

    pub fn from_mp4_bytes(name: impl Into<String>, mp4_bytes: &[u8]) -> Result<Self> {
        let encoded = pack_mp4_video_lossless(mp4_bytes)?;
        Ok(Self::VideoMp4Gop {
            name: name.into(),
            encoded,
        })
    }

    pub fn from_raw_video_u8(
        name: impl Into<String>,
        frames_flat: &[u8],
        spec: RawVideoSpec,
        profile: CompressionProfile,
    ) -> Result<Self> {
        let encoded = encode_raw_video_u8_gop(
            frames_flat,
            spec.frame_count,
            spec.width,
            spec.height,
            spec.channels,
            spec.gop_size,
            profile,
        )?;
        Ok(Self::VideoRawU8Gop {
            name: name.into(),
            width: spec.width,
            height: spec.height,
            channels: spec.channels,
            fps_num: spec.fps_num,
            fps_den: spec.fps_den,
            total_frames: spec.frame_count,
            encoded,
        })
    }

    fn payload_bytes(&self) -> &[u8] {
        match self {
            Self::AudioF32 { encoded, .. } | Self::AudioI16 { encoded, .. } => &encoded.payload,
            Self::AudioF32Pair { encoded, .. } => &encoded.payload,
            Self::VideoMp4Gop { encoded, .. } => &encoded.payload,
            Self::VideoRawU8Gop { encoded, .. } => &encoded.payload,
        }
    }

    fn uncompressed_bytes(&self) -> u64 {
        match self {
            Self::AudioF32 {
                channels, encoded, ..
            } => encoded.total_units * (*channels as u64) * 4,
            Self::AudioF32Pair {
                channels, encoded, ..
            } => encoded.total_units * (*channels as u64) * 4 * 2,
            Self::AudioI16 {
                channels, encoded, ..
            } => encoded.total_units * (*channels as u64) * 2,
            Self::VideoMp4Gop { encoded, .. } => encoded.payload.len() as u64,
            Self::VideoRawU8Gop {
                width,
                height,
                channels,
                total_frames,
                ..
            } => (*total_frames as u64) * (*width as u64) * (*height as u64) * (*channels as u64),
        }
    }

    fn raw_blake3(&self) -> [u8; 32] {
        match self {
            Self::AudioF32 { encoded, .. } | Self::AudioI16 { encoded, .. } => encoded.raw_blake3,
            Self::AudioF32Pair { encoded, .. } => encoded.pair_blake3,
            Self::VideoMp4Gop { encoded, .. } => encoded.raw_blake3,
            Self::VideoRawU8Gop { encoded, .. } => encoded.raw_blake3,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RecordInput {
    pub record_id: String,
    pub split: Split,
    pub sampling_weight: f32,
    pub entity_key: Option<String>,
    pub entity_metadata_json: Option<Vec<u8>>,
    pub streams: Vec<PreparedStream>,
}

#[derive(Debug, Clone)]
pub struct WriteStats {
    pub records_written: usize,
    pub streams_written: usize,
    pub deduplicated_streams: usize,
    pub shard_count: usize,
    pub total_uncompressed_bytes: u64,
    pub total_compressed_payload_bytes: u64,
    pub total_shard_disk_bytes: u64,
    pub index_bytes: u64,
}

#[derive(Clone, Copy)]
struct DedupTarget {
    shard_id: u32,
    data_offset: u64,
    data_len: u64,
    first_chunk_idx: u32,
    chunk_count: u32,
    extra_offset: u32,
    extra_len: u32,
}

/// Streaming writer that packs audio & video records into aligned `.sset` shards + `meta.sidx`.
pub struct DatasetWriter {
    out_dir: PathBuf,
    cfg: WriterConfig,
    dataset_uuid: [u8; 16],
    index: IndexBuilder,
    current_shard: Option<ShardWriter>,
    next_shard_id: u32,
    dedup_map: HashMap<([u8; 32], u8), DedupTarget>,
    dedup_hits: usize,
    total_uncompressed: u64,
    total_compressed: u64,
    total_shard_disk_bytes: u64,
}

impl DatasetWriter {
    pub fn create(out_dir: impl AsRef<Path>, cfg: WriterConfig) -> Result<Self> {
        let out_dir = out_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&out_dir)?;

        // Derive a deterministic-safe unique UUID from timestamp + dir path.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let mut h = blake3::Hasher::new();
        h.update(&now.to_le_bytes());
        h.update(out_dir.to_string_lossy().as_bytes());
        let uuid: [u8; 16] = h.finalize().as_bytes()[..16].try_into().unwrap();

        Ok(Self {
            out_dir,
            cfg,
            dataset_uuid: uuid,
            index: IndexBuilder::new(uuid),
            current_shard: None,
            next_shard_id: 0,
            dedup_map: HashMap::new(),
            dedup_hits: 0,
            total_uncompressed: 0,
            total_compressed: 0,
            total_shard_disk_bytes: 0,
        })
    }

    pub fn config(&self) -> &WriterConfig {
        &self.cfg
    }

    fn ensure_shard(&mut self, incoming_bytes: u64) -> Result<&mut ShardWriter> {
        let need_rotate = match &self.current_shard {
            None => true,
            Some(sw) => {
                sw.current_size() > solidset_format::SUPERBLOCK_ALIGN
                    && sw.current_size() + incoming_bytes > self.cfg.max_shard_bytes
            }
        };
        if need_rotate {
            self.finish_current_shard()?;
            let shard_id = self.next_shard_id;
            self.next_shard_id += 1;
            let filename = format!("shard_{shard_id:04}.sset");
            let path = self.out_dir.join(&filename);
            let prealloc = if self.cfg.preallocate_shards {
                Some(self.cfg.max_shard_bytes.min(512 * 1024 * 1024))
            } else {
                None
            };
            let sw = ShardWriter::create(&path, shard_id, self.dataset_uuid, prealloc)?;
            self.current_shard = Some(sw);
        }
        Ok(self.current_shard.as_mut().unwrap())
    }

    fn finish_current_shard(&mut self) -> Result<()> {
        if let Some(sw) = self.current_shard.take() {
            let filename = sw
                .path()
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            let mut entry = sw.finish()?;
            self.total_shard_disk_bytes += entry.file_size;
            entry.filename_str_id = self.index.intern_string(&filename);
            self.index.push_shard(entry);
        }
        Ok(())
    }

    /// Appends one prepared multimodal record into the active 4 KiB-aligned shard.
    pub fn write_record(&mut self, input: RecordInput) -> Result<u32> {
        if input.streams.is_empty() {
            return Err(SolidSetError::Invalid(
                "record must have >= 1 stream".into(),
            ));
        }
        let est_bytes: u64 = input
            .streams
            .iter()
            .map(|s| s.payload_bytes().len() as u64)
            .sum();
        self.ensure_shard(est_bytes)?;

        let entity_idx = match (&input.entity_key, &input.entity_metadata_json) {
            (Some(k), Some(blob)) => self.index.intern_entity(k, blob)?,
            _ => u32::MAX,
        };

        let sw = self.current_shard.as_mut().unwrap();
        let shard_id = sw.shard_id();
        let rec_start = sw.begin_record()?;

        let first_stream_idx = self.index.stream_count() as u32;
        let mut modality_mask = 0u8;

        for st in &input.streams {
            let uncomp = st.uncompressed_bytes();
            let raw_b3 = st.raw_blake3();
            let (
                modality,
                codec_id,
                dtype,
                rate_num,
                rate_den,
                dim0,
                dim1,
                frame_units,
                base_flags,
            ) = match st {
                PreparedStream::AudioF32 {
                    sample_rate,
                    channels,
                    encoded,
                    ..
                } => (
                    Modality::Audio,
                    CodecId::AudioF32Framed,
                    SampleDtype::F32,
                    *sample_rate,
                    1,
                    *channels,
                    0,
                    encoded.frame_units,
                    if *channels > 1 {
                        STREAM_FLAG_INTERLEAVED
                    } else {
                        0
                    },
                ),
                PreparedStream::AudioF32Pair {
                    sample_rate,
                    channels,
                    encoded,
                    ..
                } => (
                    Modality::Audio,
                    CodecId::AudioF32PairFramed,
                    SampleDtype::F32,
                    *sample_rate,
                    1,
                    *channels,
                    0,
                    encoded.frame_units,
                    if *channels > 1 {
                        STREAM_FLAG_INTERLEAVED
                    } else {
                        0
                    },
                ),
                PreparedStream::AudioI16 {
                    sample_rate,
                    channels,
                    encoded,
                    ..
                } => (
                    Modality::Audio,
                    CodecId::AudioI16Framed,
                    SampleDtype::I16,
                    *sample_rate,
                    1,
                    *channels,
                    0,
                    encoded.frame_units,
                    if *channels > 1 {
                        STREAM_FLAG_INTERLEAVED
                    } else {
                        0
                    },
                ),
                PreparedStream::VideoMp4Gop { encoded, .. } => (
                    Modality::Video,
                    CodecId::VideoGopBitstream,
                    SampleDtype::Bitstream,
                    encoded.extra.timescale,
                    1,
                    encoded.extra.width,
                    encoded.extra.height,
                    0,
                    STREAM_FLAG_VAR_CHUNKS,
                ),
                PreparedStream::VideoRawU8Gop {
                    width,
                    height,
                    fps_num,
                    fps_den,
                    ..
                } => (
                    Modality::Video,
                    CodecId::VideoRawLosslessGop,
                    SampleDtype::U8,
                    *fps_num,
                    *fps_den,
                    *width,
                    *height,
                    0,
                    STREAM_FLAG_VAR_CHUNKS,
                ),
            };

            modality_mask |= modality.mask();
            let name_str_id = match st {
                PreparedStream::AudioF32 { name, .. }
                | PreparedStream::AudioF32Pair { name, .. }
                | PreparedStream::AudioI16 { name, .. }
                | PreparedStream::VideoMp4Gop { name, .. }
                | PreparedStream::VideoRawU8Gop { name, .. } => self.index.intern_string(name),
            };
            let total_units = match st {
                PreparedStream::AudioF32 { encoded, .. }
                | PreparedStream::AudioI16 { encoded, .. } => encoded.total_units,
                PreparedStream::AudioF32Pair { encoded, .. } => encoded.total_units,
                PreparedStream::VideoMp4Gop { encoded, .. } => encoded.extra.total_frames as u64,
                PreparedStream::VideoRawU8Gop { total_frames, .. } => *total_frames as u64,
            };

            let dedup_key = (raw_b3, codec_id as u8);
            let (
                st_shard,
                data_offset,
                data_len,
                first_chunk_idx,
                chunk_count,
                extra_offset,
                extra_len,
                flags,
            ) = if self.cfg.deduplicate_streams
                && let Some(&target) = self.dedup_map.get(&dedup_key)
            {
                self.dedup_hits += 1;
                self.total_uncompressed += uncomp;
                self.index.add_byte_totals(uncomp, 0);
                (
                    target.shard_id,
                    target.data_offset,
                    target.data_len,
                    target.first_chunk_idx,
                    target.chunk_count,
                    target.extra_offset,
                    target.extra_len,
                    base_flags | STREAM_FLAG_DEDUPLICATED,
                )
            } else {
                let payload = st.payload_bytes();
                let sw = self.current_shard.as_mut().unwrap();
                let (off, len) = sw.write_payload(payload)?;
                let (fc, cc) = match st {
                    PreparedStream::AudioF32 { encoded, .. }
                    | PreparedStream::AudioI16 { encoded, .. } => {
                        self.index.push_uniform_chunks(&encoded.chunk_end_offsets)
                    }
                    PreparedStream::AudioF32Pair { encoded, .. } => {
                        self.index.push_uniform_chunks(&encoded.chunk_end_offsets)
                    }
                    PreparedStream::VideoMp4Gop { encoded, .. } => {
                        self.index.push_var_chunks(&encoded.chunks)
                    }
                    PreparedStream::VideoRawU8Gop { encoded, .. } => {
                        self.index.push_var_chunks(&encoded.chunks)
                    }
                };
                let (ex_off, ex_len) = match st {
                    PreparedStream::AudioF32Pair { extra, .. } => {
                        let bytes = extra.to_bytes();
                        self.index.push_extra_blob(&bytes)
                    }
                    PreparedStream::VideoMp4Gop { encoded, .. } => {
                        let bytes = serde_json::to_vec(&encoded.extra)?;
                        self.index.push_extra_blob(&bytes)
                    }
                    PreparedStream::VideoRawU8Gop { channels, .. } => {
                        self.index.push_extra_blob(&channels.to_le_bytes())
                    }
                    _ => (0, 0),
                };

                self.total_uncompressed += uncomp;
                self.total_compressed += len;
                self.index.add_byte_totals(uncomp, len);

                if self.cfg.deduplicate_streams {
                    self.dedup_map.insert(
                        dedup_key,
                        DedupTarget {
                            shard_id,
                            data_offset: off,
                            data_len: len,
                            first_chunk_idx: fc,
                            chunk_count: cc,
                            extra_offset: ex_off,
                            extra_len: ex_len,
                        },
                    );
                }
                (shard_id, off, len, fc, cc, ex_off, ex_len, base_flags)
            };

            self.index.push_stream(StreamEntry {
                data_offset,
                data_len,
                total_units,
                blake3: raw_b3,
                name_str_id,
                shard_id: st_shard,
                rate_num,
                rate_den,
                dim0,
                dim1,
                frame_units,
                first_chunk_idx,
                chunk_count,
                extra_offset,
                extra_len,
                modality: modality as u8,
                codec_id: codec_id as u8,
                dtype: dtype as u8,
                flags,
            });
        }

        let rec_end = self.current_shard.as_ref().unwrap().current_size();
        let rec_id_str = self.index.intern_string(&input.record_id);
        let rec_idx = self.index.push_record(RecordEntry {
            byte_offset: rec_start,
            record_idx: 0,
            record_id_str_id: rec_id_str,
            shard_id,
            byte_len: (rec_end - rec_start) as u32,
            first_stream_idx,
            entity_idx,
            sampling_weight: input.sampling_weight,
            _pad0: 0,
            stream_count: input.streams.len() as u16,
            flags: 0,
            split: input.split as u8,
            modality_mask,
            _pad1: [0; 2],
        });
        Ok(rec_idx)
    }

    pub fn add_column(&mut self, name: impl Into<String>, values: ColumnValues) -> Result<()> {
        self.index.add_column(name, values)?;
        Ok(())
    }

    pub fn set_dataset_meta_json(&mut self, json_bytes: Vec<u8>) {
        self.index.set_dataset_meta_json(json_bytes);
    }

    pub fn finish(mut self) -> Result<WriteStats> {
        self.finish_current_shard()?;
        let records_written = self.index.record_count();
        let streams_written = self.index.stream_count();
        let shard_count = self.next_shard_id as usize;

        let idx_path = self.out_dir.join("meta.sidx");
        self.index.write_to_file(&idx_path)?;
        let index_bytes = std::fs::metadata(&idx_path)?.len();

        Ok(WriteStats {
            records_written,
            streams_written,
            deduplicated_streams: self.dedup_hits,
            shard_count,
            total_uncompressed_bytes: self.total_uncompressed,
            total_compressed_payload_bytes: self.total_compressed,
            total_shard_disk_bytes: self.total_shard_disk_bytes,
            index_bytes,
        })
    }
}

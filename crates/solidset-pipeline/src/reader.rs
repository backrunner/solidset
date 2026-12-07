use std::sync::Arc;

use rayon::prelude::*;
use solidset_codec::{
    DecodedVideoPacket, PairedWavExtra, VideoTrackExtra, decode_audio_f32_full,
    decode_audio_f32_pair_full, decode_audio_f32_pair_slice_into, decode_audio_f32_slice,
    decode_audio_f32_slice_into, decode_audio_i16_slice, decode_raw_video_u8_slice,
    scale_f32_inplace, unpack_video_gop_chunks,
};
use solidset_format::{CodecId, MmapIndex, SampleDtype, StreamEntry};
use solidset_io::{AccessHint, ReadRequest, StorageEngine};

use crate::cache::{BlockKey, CompressedBlockCache};
use crate::error::{PipelineError, Result};

/// One audio-pair crop + gain request (matches `SoundExDataset.__getitem__` semantics exactly).
#[derive(Debug, Clone, Copy)]
pub struct AudioPairRequest {
    pub record_idx: usize,
    pub crop_start: u64,
    pub segment_length: usize,
    pub gain: f32,
}

/// Contiguous decoded batch of paired audio `[batch_size, segment_length]`,
/// ready for zero-copy export to NumPy / PyTorch via Buffer Protocol / DLPack.
#[derive(Debug)]
pub struct AudioPairBatch {
    pub batch_size: usize,
    pub segment_length: usize,
    pub degraded: Vec<f32>,
    pub clean: Vec<f32>,
    pub record_indices: Vec<usize>,
    pub crop_starts: Vec<u64>,
}

/// Full decoded audio pair plus original WAV framing metadata for byte-identical unpacking.
#[derive(Debug)]
pub struct UnpackedAudioPair {
    pub clean: Vec<f32>,
    pub degraded: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
    pub extra: Option<PairedWavExtra>,
}

/// Decoded video slice returned by `SolidReader::read_video_slice`.
#[derive(Debug)]
pub enum VideoSlice {
    /// Bit-exact compressed bitstream packets covering the requested frame range (starting at an IDR keyframe).
    Bitstream {
        extra: VideoTrackExtra,
        packets: Vec<DecodedVideoPacket>,
        first_frame_idx: u32,
    },
    /// Bit-exact decoded raw frames `[frame_count, height, width, channels]` (`u8`).
    RawU8 {
        frames: Vec<u8>,
        frame_count: u32,
        width: u32,
        height: u32,
        channels: u32,
    },
}

/// Thread-safe, zero-copy-index random & batched reader over a SolidSet dataset.
pub struct SolidReader {
    index: Arc<MmapIndex>,
    engine: Arc<dyn StorageEngine>,
    cache: Option<Arc<CompressedBlockCache>>,
}

impl SolidReader {
    pub fn new(
        index: Arc<MmapIndex>,
        engine: Arc<dyn StorageEngine>,
        cache_bytes: Option<usize>,
    ) -> Self {
        let cache = match cache_bytes {
            Some(0) => None,
            Some(n) => Some(Arc::new(CompressedBlockCache::new(n))),
            None => {
                if engine.bypasses_os_cache() {
                    Some(Arc::new(CompressedBlockCache::new(512 * 1024 * 1024)))
                } else {
                    None
                }
            }
        };
        Self {
            index,
            engine,
            cache,
        }
    }

    #[inline]
    pub fn index(&self) -> &Arc<MmapIndex> {
        &self.index
    }

    #[inline]
    pub fn engine(&self) -> &Arc<dyn StorageEngine> {
        &self.engine
    }

    pub fn backend_name(&self) -> &'static str {
        self.engine.backend_name()
    }

    fn get_stream(&self, record_idx: usize, stream_name: &str) -> Result<&StreamEntry> {
        let rec = self
            .index
            .records()
            .get(record_idx)
            .ok_or(PipelineError::InvalidRecord(record_idx))?;
        self.index
            .find_stream(rec, stream_name)
            .ok_or_else(|| PipelineError::StreamNotFound {
                record_idx,
                name: stream_name.to_owned(),
            })
    }

    fn find_pair_stream(&self, record_idx: usize) -> Option<&StreamEntry> {
        let rec = self.index.records().get(record_idx)?;
        self.index
            .find_stream(rec, "pair")
            .filter(|s| s.codec_id == CodecId::AudioF32PairFramed as u8)
    }

    fn read_bytes_cached(&self, req: ReadRequest) -> Result<Vec<u8>> {
        if req.len == 0 {
            return Ok(Vec::new());
        }
        if let Some(ref cache) = self.cache {
            let key = BlockKey {
                shard_id: req.shard_id,
                offset: req.offset,
                len: req.len as u32,
            };
            if let Some(hit) = cache.get(key) {
                return Ok(hit.to_vec());
            }
            let slice = self.engine.read_at(req)?;
            if req.hint == AccessHint::Training {
                cache.insert(key, &slice);
            }
            return Ok(slice.to_vec());
        }
        Ok(self.engine.read_at(req)?.to_vec())
    }

    /// Reads and decodes a sub-clip `[unit_start .. unit_start + unit_len)` of a lossless audio stream.
    /// Transparently supports both standalone streams and joint `"pair"` records when asking for
    /// `"clean"` or `"degraded"`.
    pub fn read_audio_f32_slice(
        &self,
        record_idx: usize,
        stream_name: &str,
        unit_start: u64,
        unit_len: u64,
        hint: AccessHint,
    ) -> Result<Vec<f32>> {
        if let Ok(st) = self.get_stream(record_idx, stream_name) {
            let codec = CodecId::from_u8(st.codec_id)?;
            let (off, len, first_frame, frame_count, skip) =
                self.index.plan_uniform_slice(st, unit_start, unit_len)?;
            if frame_count == 0 {
                return Ok(Vec::new());
            }
            let data_slice = self.engine.read_at(ReadRequest {
                shard_id: st.shard_id,
                offset: off,
                len: len as usize,
                hint,
            })?;
            let ends = self.index.stream_uniform_chunks(st);
            return match codec {
                CodecId::AudioF32Framed => Ok(decode_audio_f32_slice(
                    &data_slice,
                    ends,
                    first_frame,
                    frame_count,
                    st.dim0,
                    skip,
                    unit_len as usize,
                )?),
                CodecId::AudioI16Framed => {
                    let ints = decode_audio_i16_slice(
                        &data_slice,
                        ends,
                        first_frame,
                        frame_count,
                        st.dim0,
                        skip,
                        unit_len as usize,
                    )?;
                    const SCALE: f32 = 1.0 / 32768.0;
                    Ok(ints.into_iter().map(|v| (v as f32) * SCALE).collect())
                }
                _ => Err(PipelineError::UnsupportedStream(format!(
                    "stream '{stream_name}' has non-audio codec {codec:?}"
                ))),
            };
        }

        // Transparent fallback when record uses joint `"pair"` codec and caller asked for `"clean"`/`"degraded"`.
        if (stream_name == "clean" || stream_name == "degraded")
            && let Some(st) = self.find_pair_stream(record_idx)
        {
            let take = unit_len.min(st.total_units.saturating_sub(unit_start)) as usize;
            let (deg, clean) = self.read_audio_pair_f32(
                AudioPairRequest {
                    record_idx,
                    crop_start: unit_start,
                    segment_length: take,
                    gain: 1.0,
                },
                hint,
            )?;
            return Ok(if stream_name == "clean" { clean } else { deg });
        }

        Err(PipelineError::StreamNotFound {
            record_idx,
            name: stream_name.to_owned(),
        })
    }

    /// Reads an exact `i16` PCM audio slice without float conversion.
    pub fn read_audio_i16_slice(
        &self,
        record_idx: usize,
        stream_name: &str,
        unit_start: u64,
        unit_len: u64,
        hint: AccessHint,
    ) -> Result<Vec<i16>> {
        let st = self.get_stream(record_idx, stream_name)?;
        let codec = CodecId::from_u8(st.codec_id)?;
        if codec != CodecId::AudioI16Framed {
            return Err(PipelineError::UnsupportedStream(format!(
                "expected AudioI16Framed, got {codec:?}"
            )));
        }
        let (off, len, first_frame, frame_count, skip) =
            self.index.plan_uniform_slice(st, unit_start, unit_len)?;
        if frame_count == 0 {
            return Ok(Vec::new());
        }
        let data_slice = self.engine.read_at(ReadRequest {
            shard_id: st.shard_id,
            offset: off,
            len: len as usize,
            hint,
        })?;
        let ends = self.index.stream_uniform_chunks(st);
        Ok(decode_audio_i16_slice(
            &data_slice,
            ends,
            first_frame,
            frame_count,
            st.dim0,
            skip,
            unit_len as usize,
        )?)
    }

    /// Reads a paired `(degraded, clean)` audio sample with crop-pushdown, zero-padding,
    /// and NEON/AVX2 multiplicative gain.
    ///
    /// Uses a **single disk I/O** on `AudioF32PairFramed` records (and fused 2-stream batch on legacy).
    pub fn read_audio_pair_f32(
        &self,
        req: AudioPairRequest,
        hint: AccessHint,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut deg = vec![0.0_f32; req.segment_length];
        let mut clean = vec![0.0_f32; req.segment_length];

        if let Some(st) = self.find_pair_stream(req.record_idx) {
            let take =
                (req.segment_length as u64).min(st.total_units.saturating_sub(req.crop_start));
            let (off, len, ff, fc, skip) =
                self.index.plan_uniform_slice(st, req.crop_start, take)?;
            let slice = self.engine.read_at(ReadRequest {
                shard_id: st.shard_id,
                offset: off,
                len: len as usize,
                hint,
            })?;
            let ends = self.index.stream_uniform_chunks(st);
            decode_audio_f32_pair_slice_into(
                &slice,
                ends,
                ff,
                fc,
                st.dim0,
                skip,
                take as usize,
                req.gain,
                &mut deg,
                &mut clean,
            )?;
            return Ok((deg, clean));
        }

        // Fallback for separate `"degraded"` + `"clean"` streams
        let st_deg = self.get_stream(req.record_idx, "degraded")?;
        let st_clean = self.get_stream(req.record_idx, "clean")?;
        let take =
            (req.segment_length as u64).min(st_deg.total_units.saturating_sub(req.crop_start));
        let p_deg = self
            .index
            .plan_uniform_slice(st_deg, req.crop_start, take)?;
        let p_clean = self
            .index
            .plan_uniform_slice(st_clean, req.crop_start, take)?;
        let slices = self.engine.read_batch(&[
            ReadRequest {
                shard_id: st_deg.shard_id,
                offset: p_deg.0,
                len: p_deg.1 as usize,
                hint,
            },
            ReadRequest {
                shard_id: st_clean.shard_id,
                offset: p_clean.0,
                len: p_clean.1 as usize,
                hint,
            },
        ])?;
        decode_stream_f32_into(
            &self.index,
            st_deg,
            &slices[0],
            p_deg,
            take as usize,
            req.gain,
            &mut deg,
        )?;
        decode_stream_f32_into(
            &self.index,
            st_clean,
            &slices[1],
            p_clean,
            take as usize,
            req.gain,
            &mut clean,
        )?;
        Ok((deg, clean))
    }

    /// Reads the complete uncropped `(clean, degraded)` audio pair + original WAV framing for unpacking.
    pub fn read_audio_pair_full_for_unpack(&self, record_idx: usize) -> Result<UnpackedAudioPair> {
        if let Some(st) = self.find_pair_stream(record_idx) {
            let slice = self.engine.read_at(ReadRequest {
                shard_id: st.shard_id,
                offset: st.data_offset,
                len: st.data_len as usize,
                hint: AccessHint::Validation,
            })?;
            let ends = self.index.stream_uniform_chunks(st);
            let (clean, degraded) =
                decode_audio_f32_pair_full(&slice, ends, st.dim0, st.total_units)?;
            let extra_raw = self.index.stream_extra(st);
            let extra = if extra_raw.is_empty() {
                None
            } else {
                Some(PairedWavExtra::from_bytes(extra_raw)?)
            };
            return Ok(UnpackedAudioPair {
                clean,
                degraded,
                sample_rate: st.rate_num,
                channels: st.dim0 as u16,
                extra,
            });
        }

        let st_c = self.get_stream(record_idx, "clean")?;
        let st_d = self.get_stream(record_idx, "degraded")?;
        let clean = self.read_audio_f32_slice(
            record_idx,
            "clean",
            0,
            st_c.total_units,
            AccessHint::Validation,
        )?;
        let degraded = self.read_audio_f32_slice(
            record_idx,
            "degraded",
            0,
            st_d.total_units,
            AccessHint::Validation,
        )?;
        Ok(UnpackedAudioPair {
            clean,
            degraded,
            sample_rate: st_c.rate_num,
            channels: st_c.dim0 as u16,
            extra: None,
        })
    }

    /// Issues asynchronous OS readahead (`F_RDADVISE` / `POSIX_FADV_WILLNEED`) for upcoming audio pairs.
    pub fn advise_audio_pair_batch(&self, items: &[AudioPairRequest]) {
        for item in items {
            if let Some(st) = self.find_pair_stream(item.record_idx) {
                let take = (item.segment_length as u64)
                    .min(st.total_units.saturating_sub(item.crop_start));
                if let Ok((off, len, _, _, _)) =
                    self.index.plan_uniform_slice(st, item.crop_start, take)
                {
                    self.engine.advise_willneed(st.shard_id, off, len as usize);
                }
            } else if let (Ok(st_deg), Ok(st_clean)) = (
                self.get_stream(item.record_idx, "degraded"),
                self.get_stream(item.record_idx, "clean"),
            ) {
                let take = (item.segment_length as u64)
                    .min(st_deg.total_units.saturating_sub(item.crop_start));
                if let Ok((off, len, _, _, _)) =
                    self.index.plan_uniform_slice(st_deg, item.crop_start, take)
                {
                    self.engine
                        .advise_willneed(st_deg.shard_id, off, len as usize);
                }
                if let Ok((off, len, _, _, _)) =
                    self.index
                        .plan_uniform_slice(st_clean, item.crop_start, take)
                {
                    self.engine
                        .advise_willneed(st_clean.shard_id, off, len as usize);
                }
            }
        }
    }

    /// High-throughput batched paired-audio fetch & zero-allocation parallel SIMD decode
    /// directly into two contiguous `[batch_size, segment_length]` `Vec<f32>` buffers.
    pub fn read_audio_pair_batch_f32(
        &self,
        items: &[AudioPairRequest],
        hint: AccessHint,
    ) -> Result<AudioPairBatch> {
        let b = items.len();
        if b == 0 {
            return Ok(AudioPairBatch {
                batch_size: 0,
                segment_length: 0,
                degraded: Vec::new(),
                clean: Vec::new(),
                record_indices: Vec::new(),
                crop_starts: Vec::new(),
            });
        }
        let seg_len = items[0].segment_length;

        // Fast path: check if all records in this batch use the joint `"pair"` codec (half the I/Os!).
        let all_joint = items
            .iter()
            .all(|it| self.find_pair_stream(it.record_idx).is_some());

        let mut degraded = vec![0.0_f32; b * seg_len];
        let mut clean = vec![0.0_f32; b * seg_len];

        if all_joint {
            type PlanTuple = (u64, u64, usize, usize, usize);
            let mut plans: Vec<(&StreamEntry, PlanTuple, usize)> = Vec::with_capacity(b);
            let mut io_reqs = Vec::with_capacity(b);

            for item in items {
                let st = self.find_pair_stream(item.record_idx).unwrap();
                let take = (seg_len as u64).min(st.total_units.saturating_sub(item.crop_start));
                let p = self.index.plan_uniform_slice(st, item.crop_start, take)?;
                io_reqs.push(ReadRequest {
                    shard_id: st.shard_id,
                    offset: p.0,
                    len: p.1 as usize,
                    hint,
                });
                plans.push((st, p, take as usize));
            }

            // ONE batched OS read of ONLY `B` contiguous ranges!
            let slices = self.engine.read_batch(&io_reqs)?;

            // Zero-allocation parallel decode directly into contiguous [B, seg_len] batch buffers!
            let deg_chunks: Vec<&mut [f32]> = degraded.chunks_exact_mut(seg_len).collect();
            let clean_chunks: Vec<&mut [f32]> = clean.chunks_exact_mut(seg_len).collect();

            deg_chunks
                .into_par_iter()
                .zip(clean_chunks.into_par_iter())
                .enumerate()
                .try_for_each(|(i, (dst_d, dst_c))| -> Result<()> {
                    let (st, (_, _, ff, fc, skip), take) = plans[i];
                    let ends = self.index.stream_uniform_chunks(st);
                    decode_audio_f32_pair_slice_into(
                        &slices[i],
                        ends,
                        ff,
                        fc,
                        st.dim0,
                        skip,
                        take,
                        items[i].gain,
                        dst_d,
                        dst_c,
                    )?;
                    Ok(())
                })?;

            return Ok(AudioPairBatch {
                batch_size: b,
                segment_length: seg_len,
                degraded,
                clean,
                record_indices: items.iter().map(|x| x.record_idx).collect(),
                crop_starts: items.iter().map(|x| x.crop_start).collect(),
            });
        }

        // Legacy separate `"degraded"` + `"clean"` stream path
        type PlanTuple = (u64, u64, usize, usize, usize);
        let mut plans: Vec<(&StreamEntry, &StreamEntry, PlanTuple, PlanTuple, usize)> =
            Vec::with_capacity(b);
        let mut io_reqs = Vec::with_capacity(b * 2);

        for item in items {
            let st_deg = self.get_stream(item.record_idx, "degraded")?;
            let st_clean = self.get_stream(item.record_idx, "clean")?;
            let take = (seg_len as u64).min(st_deg.total_units.saturating_sub(item.crop_start));
            let p_deg = self
                .index
                .plan_uniform_slice(st_deg, item.crop_start, take)?;
            let p_clean = self
                .index
                .plan_uniform_slice(st_clean, item.crop_start, take)?;
            io_reqs.push(ReadRequest {
                shard_id: st_deg.shard_id,
                offset: p_deg.0,
                len: p_deg.1 as usize,
                hint,
            });
            io_reqs.push(ReadRequest {
                shard_id: st_clean.shard_id,
                offset: p_clean.0,
                len: p_clean.1 as usize,
                hint,
            });
            plans.push((st_deg, st_clean, p_deg, p_clean, take as usize));
        }

        let slices = self.engine.read_batch(&io_reqs)?;
        let deg_chunks: Vec<&mut [f32]> = degraded.chunks_exact_mut(seg_len).collect();
        let clean_chunks: Vec<&mut [f32]> = clean.chunks_exact_mut(seg_len).collect();

        deg_chunks
            .into_par_iter()
            .zip(clean_chunks.into_par_iter())
            .enumerate()
            .try_for_each(|(i, (dst_d, dst_c))| -> Result<()> {
                let (st_deg, st_clean, p_deg, p_clean, take) = plans[i];
                let gain = items[i].gain;
                decode_stream_f32_into(
                    &self.index,
                    st_deg,
                    &slices[2 * i],
                    p_deg,
                    take,
                    gain,
                    dst_d,
                )?;
                decode_stream_f32_into(
                    &self.index,
                    st_clean,
                    &slices[2 * i + 1],
                    p_clean,
                    take,
                    gain,
                    dst_c,
                )?;
                Ok(())
            })?;

        Ok(AudioPairBatch {
            batch_size: b,
            segment_length: seg_len,
            degraded,
            clean,
            record_indices: items.iter().map(|x| x.record_idx).collect(),
            crop_starts: items.iter().map(|x| x.crop_start).collect(),
        })
    }

    /// Reads a lossless video slice covering `[start_frame .. start_frame + frame_count)`
    /// via O(1) keyframe-aligned GOP pushdown in a single disk read.
    pub fn read_video_slice(
        &self,
        record_idx: usize,
        stream_name: &str,
        start_frame: u32,
        frame_count: u32,
        hint: AccessHint,
    ) -> Result<VideoSlice> {
        let st = self.get_stream(record_idx, stream_name)?;
        let codec = CodecId::from_u8(st.codec_id)?;
        let (off, len, first_chunk, chunk_count) =
            self.index
                .plan_video_gop_slice(st, start_frame, frame_count)?;
        let all_chunks = self.index.stream_var_chunks(st);
        let sub_chunks = &all_chunks[first_chunk..first_chunk + chunk_count];

        let raw_bytes = self.read_bytes_cached(ReadRequest {
            shard_id: st.shard_id,
            offset: off,
            len: len as usize,
            hint,
        })?;

        match codec {
            CodecId::VideoGopBitstream => {
                let extra_raw = self.index.stream_extra(st);
                let extra: VideoTrackExtra = serde_json::from_slice(extra_raw).map_err(|e| {
                    PipelineError::UnsupportedStream(format!("invalid VideoTrackExtra: {e}"))
                })?;
                let packets = unpack_video_gop_chunks(&raw_bytes, sub_chunks)?;
                let first_frame_idx = sub_chunks.first().map(|c| c.unit_start).unwrap_or(0);
                Ok(VideoSlice::Bitstream {
                    extra,
                    packets,
                    first_frame_idx,
                })
            }
            CodecId::VideoRawLosslessGop => {
                let channels = match SampleDtype::from_u8(st.dtype)? {
                    SampleDtype::U8 => {
                        let extra_raw = self.index.stream_extra(st);
                        if extra_raw.len() >= 4 {
                            u32::from_le_bytes(extra_raw[0..4].try_into().unwrap())
                        } else {
                            3
                        }
                    }
                    other => {
                        return Err(PipelineError::UnsupportedStream(format!(
                            "unsupported raw video dtype {other:?}"
                        )));
                    }
                };
                let frames = decode_raw_video_u8_slice(
                    &raw_bytes,
                    sub_chunks,
                    st.dim0,
                    st.dim1,
                    channels,
                    start_frame,
                    frame_count,
                )?;
                let actual_frames = (frames.len()
                    / ((st.dim0 as usize) * (st.dim1 as usize) * (channels as usize)).max(1))
                    as u32;
                Ok(VideoSlice::RawU8 {
                    frames,
                    frame_count: actual_frames,
                    width: st.dim0,
                    height: st.dim1,
                    channels,
                })
            }
            _ => Err(PipelineError::UnsupportedStream(format!(
                "stream '{stream_name}' has non-video codec {codec:?}"
            ))),
        }
    }

    /// Performs full bit-exact lossless verification of a stream against its original BLAKE3 hash.
    pub fn verify_stream_lossless(&self, record_idx: usize, stream_name: &str) -> Result<bool> {
        let st = self.get_stream(record_idx, stream_name)?;
        let codec = CodecId::from_u8(st.codec_id)?;
        let data = self.engine.read_at(ReadRequest {
            shard_id: st.shard_id,
            offset: st.data_offset,
            len: st.data_len as usize,
            hint: AccessHint::Validation,
        })?;

        let actual_hash = match codec {
            CodecId::AudioF32Framed => {
                let ends = self.index.stream_uniform_chunks(st);
                let samples = decode_audio_f32_full(&data, ends, st.dim0, st.total_units)?;
                *blake3::hash(bytemuck::cast_slice(&samples)).as_bytes()
            }
            CodecId::AudioF32PairFramed => {
                let ends = self.index.stream_uniform_chunks(st);
                let (clean, degraded) =
                    decode_audio_f32_pair_full(&data, ends, st.dim0, st.total_units)?;
                let cb = *blake3::hash(bytemuck::cast_slice(&clean)).as_bytes();
                let db = *blake3::hash(bytemuck::cast_slice(&degraded)).as_bytes();
                let extra_raw = self.index.stream_extra(st);
                if !extra_raw.is_empty() {
                    let ex = PairedWavExtra::from_bytes(extra_raw)?;
                    if ex.clean_blake3 != cb || ex.degraded_blake3 != db {
                        return Ok(false);
                    }
                }
                let mut ph = blake3::Hasher::new();
                ph.update(&cb);
                ph.update(&db);
                *ph.finalize().as_bytes()
            }
            CodecId::AudioI16Framed => {
                let ends = self.index.stream_uniform_chunks(st);
                let samples = decode_audio_i16_slice(
                    &data,
                    ends,
                    0,
                    ends.len(),
                    st.dim0,
                    0,
                    st.total_units as usize,
                )?;
                *blake3::hash(bytemuck::cast_slice(&samples)).as_bytes()
            }
            CodecId::VideoGopBitstream => {
                let chunks = self.index.stream_var_chunks(st);
                let pkts = unpack_video_gop_chunks(&data, chunks)?;
                let mut h = blake3::Hasher::new();
                for p in &pkts {
                    h.update(&p.data);
                }
                *h.finalize().as_bytes()
            }
            CodecId::VideoRawLosslessGop => {
                let chunks = self.index.stream_var_chunks(st);
                let extra_raw = self.index.stream_extra(st);
                let channels = if extra_raw.len() >= 4 {
                    u32::from_le_bytes(extra_raw[0..4].try_into().unwrap())
                } else {
                    3
                };
                let frames = decode_raw_video_u8_slice(
                    &data,
                    chunks,
                    st.dim0,
                    st.dim1,
                    channels,
                    0,
                    st.total_units as u32,
                )?;
                *blake3::hash(&frames).as_bytes()
            }
            CodecId::RawPassthrough => *blake3::hash(&data).as_bytes(),
            CodecId::ZstdBlob => {
                let raw = zstd::stream::decode_all(&*data)
                    .map_err(|e| solidset_codec::CodecError::Backend(e.to_string()))?;
                *blake3::hash(&raw).as_bytes()
            }
            CodecId::AudioI24Framed => {
                return Err(PipelineError::UnsupportedStream(
                    "AudioI24Framed verification not yet wired".into(),
                ));
            }
        };

        Ok(actual_hash == st.blake3)
    }
}

#[inline]
fn decode_stream_f32_into(
    index: &MmapIndex,
    st: &StreamEntry,
    bytes: &[u8],
    plan: (u64, u64, usize, usize, usize),
    take: usize,
    gain: f32,
    dst: &mut [f32],
) -> Result<()> {
    let (_, _, first_frame, frame_count, skip) = plan;
    let ends = index.stream_uniform_chunks(st);
    match CodecId::from_u8(st.codec_id)? {
        CodecId::AudioF32Framed => {
            decode_audio_f32_slice_into(
                bytes,
                ends,
                first_frame,
                frame_count,
                st.dim0,
                skip,
                take,
                gain,
                dst,
            )?;
            Ok(())
        }
        CodecId::AudioI16Framed => {
            let ints =
                decode_audio_i16_slice(bytes, ends, first_frame, frame_count, st.dim0, skip, take)?;
            const SCALE: f32 = 1.0 / 32768.0;
            let n = ints.len().min(dst.len());
            for i in 0..n {
                dst[i] = (ints[i] as f32) * SCALE;
            }
            if n < dst.len() {
                dst[n..].fill(0.0);
            }
            scale_f32_inplace(&mut dst[..n], gain);
            Ok(())
        }
        other => Err(PipelineError::UnsupportedStream(format!(
            "unsupported audio codec {other:?}"
        ))),
    }
}

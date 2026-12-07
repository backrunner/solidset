use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use crossbeam_channel::{Receiver, bounded};
use numpy::{PyArray1, PyArray2, PyArray4, PyArrayMethods};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use rayon::prelude::*;
use solidset::{
    AccessHint, AudioPairPrefetcher as RustPrefetcher, AudioPairRequest, CompressionProfile,
    IoConfig, IoMode, SolidDataset as RustDataset, SoundExPackOptions, Split, VideoSlice,
    WriterConfig, clone_file_cow as rust_clone_file_cow, host_ram_bytes as rust_host_ram_bytes,
    pack_soundex_processed, pack_video_mp4_dir, sample_quasi_random_epoch, sample_weighted_epoch,
    unpack_soundex_processed, unpack_video_mp4_dir,
};

fn parse_io_mode(s: &str) -> PyResult<IoMode> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(IoMode::Auto),
        "mmap" => Ok(IoMode::Mmap),
        "pread" => Ok(IoMode::Pread),
        "direct" | "nocache" => Ok(IoMode::Direct),
        "uring_buffered" | "uring-buffered" | "io_uring_buffered" => Ok(IoMode::IoUringBuffered),
        "uring_direct" | "uring-direct" | "io_uring_direct" => Ok(IoMode::IoUringDirect),
        other => Err(PyValueError::new_err(format!("unknown io_mode: {other}"))),
    }
}

fn parse_profile(s: &str) -> PyResult<CompressionProfile> {
    match s.to_ascii_lowercase().as_str() {
        "fast" => Ok(CompressionProfile::Fast),
        "balanced" => Ok(CompressionProfile::Balanced),
        "max" => Ok(CompressionProfile::Max),
        other => Err(PyValueError::new_err(format!(
            "unknown compression profile: {other}"
        ))),
    }
}

fn map_err(e: impl std::fmt::Display) -> PyErr {
    PyIOError::new_err(e.to_string())
}

type PyPair1D<'py> = (Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>);
type PyPair2D<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>);
type PyPrefetchItem<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Vec<usize>,
    Vec<u64>,
);

#[pyclass(name = "AudioPairPrefetcher")]
struct PyAudioPairPrefetcher {
    inner: Option<RustPrefetcher>,
}

#[pymethods]
impl PyAudioPairPrefetcher {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<PyPrefetchItem<'py>>> {
        let Some(ref mut pf) = slf.inner else {
            return Ok(None);
        };
        // Release the GIL while waiting for the Rust async prefetcher thread!
        let next_res = py.allow_threads(|| pf.next_batch());
        match next_res {
            None => {
                slf.inner = None;
                Ok(None)
            }
            Some(Err(e)) => {
                slf.inner = None;
                Err(map_err(e))
            }
            Some(Ok(batch)) => {
                let b = batch.batch_size;
                let l = batch.segment_length;
                // Zero-copy handover of Rust Vec<f32> ownership directly to NumPy 2D arrays!
                let deg_arr = PyArray1::from_vec(py, batch.degraded)
                    .reshape([b, l])
                    .map_err(map_err)?;
                let clean_arr = PyArray1::from_vec(py, batch.clean)
                    .reshape([b, l])
                    .map_err(map_err)?;
                Ok(Some((
                    deg_arr,
                    clean_arr,
                    batch.record_indices,
                    batch.crop_starts,
                )))
            }
        }
    }
}

struct MultiBatchResult {
    batch_size: usize,
    segment_length: usize,
    degraded: Vec<f32>,
    clean: Vec<f32>,
    ds_indices: Vec<usize>,
    record_indices: Vec<usize>,
    crop_starts: Vec<u64>,
}

/// Multi-corpus GIL-free Rust async prefetcher (backs `ConcatDataset([music, speech])` seamlessly!).
#[pyclass(name = "MultiAudioPairPrefetcher")]
struct PyMultiAudioPairPrefetcher {
    rx: Option<Receiver<Result<MultiBatchResult, String>>>,
}

#[pymethods]
impl PyMultiAudioPairPrefetcher {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[allow(clippy::type_complexity)]
    fn __next__<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<
        Option<(
            Bound<'py, PyArray2<f32>>,
            Bound<'py, PyArray2<f32>>,
            Vec<usize>,
            Vec<usize>,
            Vec<u64>,
        )>,
    > {
        let Some(ref rx) = slf.rx else {
            return Ok(None);
        };
        let next = py.allow_threads(|| rx.recv().ok());
        match next {
            None => {
                slf.rx = None;
                Ok(None)
            }
            Some(Err(e)) => {
                slf.rx = None;
                Err(PyIOError::new_err(e))
            }
            Some(Ok(batch)) => {
                let deg = PyArray1::from_vec(py, batch.degraded)
                    .reshape([batch.batch_size, batch.segment_length])
                    .map_err(map_err)?;
                let clean = PyArray1::from_vec(py, batch.clean)
                    .reshape([batch.batch_size, batch.segment_length])
                    .map_err(map_err)?;
                Ok(Some((
                    deg,
                    clean,
                    batch.ds_indices,
                    batch.record_indices,
                    batch.crop_starts,
                )))
            }
        }
    }
}

#[pyclass(name = "SolidDataset")]
struct PySolidDataset {
    inner: RustDataset,
}

#[pymethods]
impl PySolidDataset {
    #[staticmethod]
    #[pyo3(signature = (path, io_mode="auto", queue_depth=128, isolate_validation_cache=true, verify_index=false))]
    fn open(
        path: String,
        io_mode: &str,
        queue_depth: usize,
        isolate_validation_cache: bool,
        verify_index: bool,
    ) -> PyResult<Self> {
        let cfg = IoConfig {
            mode: parse_io_mode(io_mode)?,
            queue_depth,
            isolate_validation_cache,
        };
        let ds = RustDataset::open_with_config(PathBuf::from(path), cfg, verify_index)
            .map_err(map_err)?;
        Ok(Self { inner: ds })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn backend_name(&self) -> &'static str {
        self.inner.backend_name()
    }

    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.summary();
        let d = PyDict::new(py);
        d.set_item("root", s.root.to_string_lossy().as_ref())?;
        d.set_item("backend_name", s.backend_name)?;
        d.set_item("records", s.records)?;
        d.set_item("streams", s.streams)?;
        d.set_item("shards", s.shards)?;
        d.set_item("entities", s.entities)?;
        d.set_item("train_records", s.train_records)?;
        d.set_item("validation_records", s.validation_records)?;
        d.set_item("test_records", s.test_records)?;
        d.set_item("uncompressed_bytes", s.uncompressed_bytes)?;
        d.set_item("compressed_payload_bytes", s.compressed_payload_bytes)?;
        d.set_item("shard_disk_bytes", s.shard_disk_bytes)?;
        d.set_item("index_bytes", s.index_bytes)?;
        d.set_item("compression_ratio", s.compression_ratio)?;
        d.set_item("columns", s.columns)?;
        Ok(d)
    }

    fn split_indices(&self, split: &str) -> Vec<usize> {
        self.inner.split_indices(Split::from_str_name(split))
    }

    fn column_names(&self) -> Vec<String> {
        self.inner
            .index()
            .column_names()
            .into_iter()
            .map(str::to_owned)
            .collect()
    }

    fn column_str(&self, col_name: &str, record_idx: usize) -> Option<String> {
        self.inner
            .index()
            .column_str(col_name, record_idx)
            .map(str::to_owned)
    }

    fn column_i64(&self, col_name: &str, record_idx: usize) -> Option<i64> {
        self.inner.index().column_i64(col_name, record_idx)
    }

    fn column_f64(&self, col_name: &str, record_idx: usize) -> Option<f64> {
        self.inner.index().column_f64(col_name, record_idx)
    }

    fn column_bool(&self, col_name: &str, record_idx: usize) -> Option<bool> {
        self.inner.index().column_bool(col_name, record_idx)
    }

    fn column_many_str(&self, col_name: &str, indices: Vec<usize>) -> Vec<String> {
        let idx = self.inner.index();
        indices
            .into_iter()
            .map(|i| idx.column_str(col_name, i).unwrap_or("").to_owned())
            .collect()
    }

    fn column_many_i64(&self, col_name: &str, indices: Vec<usize>) -> Vec<i64> {
        let idx = self.inner.index();
        indices
            .into_iter()
            .map(|i| idx.column_i64(col_name, i).unwrap_or(0))
            .collect()
    }

    fn column_many_f64(&self, col_name: &str, indices: Vec<usize>) -> Vec<f64> {
        let idx = self.inner.index();
        indices
            .into_iter()
            .map(|i| idx.column_f64(col_name, i).unwrap_or(0.0))
            .collect()
    }

    fn column_many_bool(&self, col_name: &str, indices: Vec<usize>) -> Vec<bool> {
        let idx = self.inner.index();
        indices
            .into_iter()
            .map(|i| idx.column_bool(col_name, i).unwrap_or(false))
            .collect()
    }

    fn sampling_weights(&self, indices: Vec<usize>) -> Vec<f64> {
        let idx = self.inner.index();
        indices
            .into_iter()
            .map(|i| {
                idx.column_f64("sampling_weight", i).unwrap_or_else(|| {
                    idx.records()
                        .get(i)
                        .map(|r| r.sampling_weight as f64)
                        .unwrap_or(1.0)
                })
            })
            .collect()
    }

    fn stream_total_units(&self, record_idx: usize, stream_name: &str) -> PyResult<u64> {
        let idx = self.inner.index();
        let rec = idx
            .records()
            .get(record_idx)
            .ok_or_else(|| PyValueError::new_err(format!("invalid record_idx {record_idx}")))?;
        let st = idx
            .find_stream(rec, stream_name)
            .ok_or_else(|| PyValueError::new_err(format!("stream '{stream_name}' not found")))?;
        Ok(st.total_units)
    }

    fn stream_sample_rate(&self, record_idx: usize, stream_name: &str) -> PyResult<u32> {
        let idx = self.inner.index();
        let rec = idx
            .records()
            .get(record_idx)
            .ok_or_else(|| PyValueError::new_err(format!("invalid record_idx {record_idx}")))?;
        let st = idx
            .find_stream(rec, stream_name)
            .ok_or_else(|| PyValueError::new_err(format!("stream '{stream_name}' not found")))?;
        Ok(st.rate_num)
    }

    /// Builds the exact `SoundExDataset.__getitem__["metadata"]` dictionary directly from
    /// zero-copy mmap'd columnar arrays without touching JSON.
    fn soundex_metadata<'py>(
        &self,
        py: Python<'py>,
        record_idx: usize,
        source_name: &str,
        crop_start_sample: i64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let idx = self.inner.index();
        let rec = idx
            .records()
            .get(record_idx)
            .ok_or_else(|| PyValueError::new_err(format!("invalid record_idx {record_idx}")))?;
        let split_str = Split::from_u8(rec.split)
            .map(|s| s.as_str())
            .unwrap_or("other");
        let d = PyDict::new(py);
        d.set_item("row_id", idx.column_str("row_id", record_idx).unwrap_or(""))?;
        d.set_item("corpus", idx.column_str("corpus", record_idx).unwrap_or(""))?;
        d.set_item(
            "track_id",
            idx.column_str("track_id", record_idx).unwrap_or(""),
        )?;
        d.set_item("split", split_str)?;
        d.set_item("source_name", source_name)?;
        d.set_item(
            "codec_id",
            idx.column_str("codec_id", record_idx).unwrap_or(""),
        )?;
        d.set_item("codec", idx.column_str("codec", record_idx).unwrap_or(""))?;
        d.set_item(
            "codec_mode",
            idx.column_str("codec_mode", record_idx).unwrap_or(""),
        )?;
        d.set_item(
            "codec_setting",
            idx.column_f64("codec_setting", record_idx).unwrap_or(0.0),
        )?;
        d.set_item(
            "sample_rate",
            idx.column_i64("sample_rate", record_idx).unwrap_or(44100),
        )?;
        d.set_item(
            "channel_role",
            idx.column_str("channel_role", record_idx).unwrap_or("mono"),
        )?;
        d.set_item(
            "cutoff_hz",
            idx.column_f64("measured_cutoff_hz", record_idx)
                .unwrap_or(0.0),
        )?;
        d.set_item("crop_start_sample", crop_start_sample)?;
        d.set_item(
            "held_out",
            idx.column_bool("held_out", record_idx).unwrap_or(false),
        )?;
        d.set_item(
            "genre",
            idx.column_str("genre", record_idx).unwrap_or("unlabeled"),
        )?;
        Ok(d)
    }

    /// Builds an already-collated batch metadata dict for an entire batch in ONE Rust call
    /// (zero per-sample Python dict allocations or Python-side collation loops).
    fn soundex_metadata_batch<'py>(
        &self,
        py: Python<'py>,
        record_indices: Vec<usize>,
        source_name: &str,
        crop_starts: Vec<i64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let idx = self.inner.index();
        let n = record_indices.len();
        let mut row_ids = Vec::with_capacity(n);
        let mut corpora = Vec::with_capacity(n);
        let mut track_ids = Vec::with_capacity(n);
        let mut splits = Vec::with_capacity(n);
        let mut source_names = Vec::with_capacity(n);
        let mut codec_ids = Vec::with_capacity(n);
        let mut codecs = Vec::with_capacity(n);
        let mut codec_modes = Vec::with_capacity(n);
        let mut codec_settings = Vec::with_capacity(n);
        let mut sample_rates = Vec::with_capacity(n);
        let mut channel_roles = Vec::with_capacity(n);
        let mut cutoffs = Vec::with_capacity(n);
        let mut held_outs = Vec::with_capacity(n);
        let mut genres = Vec::with_capacity(n);

        for &r in &record_indices {
            let split_str = idx
                .records()
                .get(r)
                .and_then(|rec| Split::from_u8(rec.split).ok())
                .map(|s| s.as_str())
                .unwrap_or("other");
            row_ids.push(idx.column_str("row_id", r).unwrap_or(""));
            corpora.push(idx.column_str("corpus", r).unwrap_or(""));
            track_ids.push(idx.column_str("track_id", r).unwrap_or(""));
            splits.push(split_str);
            source_names.push(source_name);
            codec_ids.push(idx.column_str("codec_id", r).unwrap_or(""));
            codecs.push(idx.column_str("codec", r).unwrap_or(""));
            codec_modes.push(idx.column_str("codec_mode", r).unwrap_or(""));
            codec_settings.push(idx.column_f64("codec_setting", r).unwrap_or(0.0));
            sample_rates.push(idx.column_i64("sample_rate", r).unwrap_or(44100));
            channel_roles.push(idx.column_str("channel_role", r).unwrap_or("mono"));
            cutoffs.push(idx.column_f64("measured_cutoff_hz", r).unwrap_or(0.0));
            held_outs.push(idx.column_bool("held_out", r).unwrap_or(false));
            genres.push(idx.column_str("genre", r).unwrap_or("unlabeled"));
        }

        let d = PyDict::new(py);
        d.set_item("row_id", row_ids)?;
        d.set_item("corpus", corpora)?;
        d.set_item("track_id", track_ids)?;
        d.set_item("split", splits)?;
        d.set_item("source_name", source_names)?;
        d.set_item("codec_id", codec_ids)?;
        d.set_item("codec", codecs)?;
        d.set_item("codec_mode", codec_modes)?;
        d.set_item("codec_setting", PyArray1::from_vec(py, codec_settings))?;
        d.set_item("sample_rate", PyArray1::from_vec(py, sample_rates))?;
        d.set_item("channel_role", channel_roles)?;
        d.set_item("cutoff_hz", PyArray1::from_vec(py, cutoffs))?;
        d.set_item("crop_start_sample", PyArray1::from_vec(py, crop_starts))?;
        d.set_item("held_out", PyArray1::from_vec(py, held_outs))?;
        d.set_item("genre", genres)?;
        Ok(d)
    }

    /// Reads an exact cropped audio slice `[start .. start + length)` into a zero-copy 1D float32 NumPy array.
    #[pyo3(signature = (record_idx, stream_name, start, length, validation=false))]
    fn read_audio_f32_slice<'py>(
        &self,
        py: Python<'py>,
        record_idx: usize,
        stream_name: &str,
        start: u64,
        length: u64,
        validation: bool,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let hint = if validation {
            AccessHint::Validation
        } else {
            AccessHint::Training
        };
        let ds = self.inner.clone();
        let name = stream_name.to_owned();
        let vec = py
            .allow_threads(move || ds.read_audio_f32_slice(record_idx, &name, start, length, hint))
            .map_err(map_err)?;
        Ok(PyArray1::from_vec(py, vec))
    }

    /// Reads a fused `(degraded, clean)` audio pair with crop-pushdown, zero-pad, and gain scaling
    /// into two zero-copy 1D float32 NumPy arrays.
    #[pyo3(signature = (record_idx, crop_start, segment_length, gain=1.0, validation=false))]
    fn read_audio_pair_f32<'py>(
        &self,
        py: Python<'py>,
        record_idx: usize,
        crop_start: u64,
        segment_length: usize,
        gain: f32,
        validation: bool,
    ) -> PyResult<PyPair1D<'py>> {
        let hint = if validation {
            AccessHint::Validation
        } else {
            AccessHint::Training
        };
        let ds = self.inner.clone();
        let req = AudioPairRequest {
            record_idx,
            crop_start,
            segment_length,
            gain,
        };
        let (deg, clean) = py
            .allow_threads(move || ds.read_audio_pair_f32(req, hint))
            .map_err(map_err)?;
        Ok((PyArray1::from_vec(py, deg), PyArray1::from_vec(py, clean)))
    }

    /// Reads an entire batch of `(degraded, clean)` audio pairs in ONE OS-batched read + parallel
    /// Rayon SIMD decode, returning two zero-copy 2D `[B, segment_length]` float32 NumPy arrays.
    #[pyo3(signature = (record_indices, crop_starts, segment_length, gains, validation=false))]
    fn read_audio_pair_batch_f32<'py>(
        &self,
        py: Python<'py>,
        record_indices: Vec<usize>,
        crop_starts: Vec<u64>,
        segment_length: usize,
        gains: Vec<f32>,
        validation: bool,
    ) -> PyResult<PyPair2D<'py>> {
        let b = record_indices.len();
        if crop_starts.len() != b || gains.len() != b {
            return Err(PyValueError::new_err(
                "record_indices, crop_starts, and gains must have equal length",
            ));
        }
        let reqs: Vec<AudioPairRequest> = (0..b)
            .map(|i| AudioPairRequest {
                record_idx: record_indices[i],
                crop_start: crop_starts[i],
                segment_length,
                gain: gains[i],
            })
            .collect();
        let hint = if validation {
            AccessHint::Validation
        } else {
            AccessHint::Training
        };
        let ds = self.inner.clone();
        let batch = py
            .allow_threads(move || ds.read_audio_pair_batch_f32(&reqs, hint))
            .map_err(map_err)?;

        let deg = PyArray1::from_vec(py, batch.degraded)
            .reshape([batch.batch_size, batch.segment_length])
            .map_err(map_err)?;
        let clean = PyArray1::from_vec(py, batch.clean)
            .reshape([batch.batch_size, batch.segment_length])
            .map_err(map_err)?;
        Ok((deg, clean))
    }

    /// Launches a background asynchronous Rust lookahead prefetcher over a pre-planned epoch
    /// of batches: `batches = list[tuple[list[int], list[int], list[float]]]` (indices, crop_starts, gains).
    #[pyo3(signature = (batches, segment_length, validation=false, prefetch_depth=4))]
    fn start_audio_pair_prefetcher(
        &self,
        batches: Vec<(Vec<usize>, Vec<u64>, Vec<f32>)>,
        segment_length: usize,
        validation: bool,
        prefetch_depth: usize,
    ) -> PyResult<PyAudioPairPrefetcher> {
        let mut plan = Vec::with_capacity(batches.len());
        for (idxs, starts, gains) in batches {
            let b = idxs.len();
            if starts.len() != b || gains.len() != b {
                return Err(PyValueError::new_err("batch plan length mismatch"));
            }
            let reqs = (0..b)
                .map(|i| AudioPairRequest {
                    record_idx: idxs[i],
                    crop_start: starts[i],
                    segment_length,
                    gain: gains[i],
                })
                .collect();
            plan.push(reqs);
        }
        let hint = if validation {
            AccessHint::Validation
        } else {
            AccessHint::Training
        };
        let pf = self
            .inner
            .prefetch_audio_pair_batches(plan, hint, prefetch_depth);
        Ok(PyAudioPairPrefetcher { inner: Some(pf) })
    }

    /// Reads a lossless GOP-indexed video slice covering `[start_frame .. start_frame + frame_count)`.
    #[pyo3(signature = (record_idx, stream_name, start_frame, frame_count, validation=false))]
    fn read_video_slice<'py>(
        &self,
        py: Python<'py>,
        record_idx: usize,
        stream_name: &str,
        start_frame: u32,
        frame_count: u32,
        validation: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let hint = if validation {
            AccessHint::Validation
        } else {
            AccessHint::Training
        };
        let ds = self.inner.clone();
        let name = stream_name.to_owned();
        let slice = py
            .allow_threads(move || {
                ds.read_video_slice(record_idx, &name, start_frame, frame_count, hint)
            })
            .map_err(map_err)?;

        let out = PyDict::new(py);
        match slice {
            VideoSlice::Bitstream {
                extra,
                packets,
                first_frame_idx,
            } => {
                out.set_item("kind", "bitstream")?;
                out.set_item("codec_fourcc", extra.codec_fourcc)?;
                out.set_item("width", extra.width)?;
                out.set_item("height", extra.height)?;
                out.set_item("timescale", extra.timescale)?;
                out.set_item("total_frames", extra.total_frames)?;
                out.set_item("stsd_entry", PyBytes::new(py, &extra.stsd_entry))?;
                out.set_item("first_frame_idx", first_frame_idx)?;
                let py_pkts = PyList::empty(py);
                for p in packets {
                    let pd = PyDict::new(py);
                    pd.set_item("pts", p.meta.pts)?;
                    pd.set_item("dts", p.meta.dts)?;
                    pd.set_item("duration", p.meta.duration)?;
                    pd.set_item("is_keyframe", p.meta.is_keyframe)?;
                    pd.set_item("data", PyBytes::new(py, &p.data))?;
                    py_pkts.append(pd)?;
                }
                out.set_item("packets", py_pkts)?;
            }
            VideoSlice::RawU8 {
                frames,
                frame_count,
                width,
                height,
                channels,
            } => {
                out.set_item("kind", "raw_u8")?;
                let arr: Bound<'py, PyArray4<u8>> = PyArray1::from_vec(py, frames)
                    .reshape([
                        frame_count as usize,
                        height as usize,
                        width as usize,
                        channels as usize,
                    ])
                    .map_err(map_err)?;
                out.set_item("frames", arr)?;
            }
        }
        Ok(out)
    }

    /// Reads the deduplicated per-entity metadata JSON (e.g. SoundEx `source_metadata` for a track).
    fn read_entity_metadata_json(&self, record_idx: usize) -> PyResult<Option<String>> {
        let idx = self.inner.index();
        let rec = idx
            .records()
            .get(record_idx)
            .ok_or_else(|| PyValueError::new_err(format!("invalid record_idx {record_idx}")))?;
        let blob = idx.read_entity_blob(rec.entity_idx).map_err(map_err)?;
        Ok(blob.map(|b| String::from_utf8_lossy(&b).into_owned()))
    }

    fn read_dataset_meta_json(&self) -> PyResult<Option<String>> {
        let blob = self
            .inner
            .index()
            .read_dataset_meta_json()
            .map_err(map_err)?;
        Ok(blob.map(|b| String::from_utf8_lossy(&b).into_owned()))
    }

    #[pyo3(signature = (max_records=None))]
    fn verify_lossless(
        &self,
        py: Python<'_>,
        max_records: Option<usize>,
    ) -> PyResult<(usize, usize)> {
        let ds = self.inner.clone();
        py.allow_threads(move || ds.verify_lossless(max_records))
            .map_err(map_err)
    }

    /// Generates an FFCV-inspired quasi-random superblock-shuffled epoch index list.
    #[pyo3(signature = (split=None, superblock_mb=8, shuffle_window=256, seed=42))]
    fn sample_quasi_random_epoch(
        &self,
        split: Option<&str>,
        superblock_mb: u64,
        shuffle_window: usize,
        seed: u64,
    ) -> Vec<usize> {
        let sp = split.map(Split::from_str_name);
        sample_quasi_random_epoch(
            self.inner.index(),
            sp,
            superblock_mb * 1024 * 1024,
            shuffle_window,
            seed,
        )
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (input_path, output_dir, profile="balanced", frame_samples=8192, shard_mb=2048, max_rows=None, split=None, wave_rows=128))]
fn pack_soundex<'py>(
    py: Python<'py>,
    input_path: String,
    output_dir: String,
    profile: &str,
    frame_samples: usize,
    shard_mb: u64,
    max_rows: Option<usize>,
    split: Option<String>,
    wave_rows: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let prof = parse_profile(profile)?;
    let opts = SoundExPackOptions {
        writer: WriterConfig {
            max_shard_bytes: shard_mb * 1024 * 1024,
            audio_frame_units: frame_samples,
            profile: prof,
            deduplicate_streams: true,
            preallocate_shards: true,
        },
        max_rows,
        split_filter: split,
        parallel_chunk_rows: wave_rows,
    };
    let stats = py
        .allow_threads(move || pack_soundex_processed(input_path, output_dir, opts, |_, _| {}))
        .map_err(map_err)?;

    let d = PyDict::new(py);
    d.set_item("records_written", stats.records_written)?;
    d.set_item("streams_written", stats.streams_written)?;
    d.set_item("deduplicated_streams", stats.deduplicated_streams)?;
    d.set_item("shard_count", stats.shard_count)?;
    d.set_item("total_uncompressed_bytes", stats.total_uncompressed_bytes)?;
    d.set_item(
        "total_compressed_payload_bytes",
        stats.total_compressed_payload_bytes,
    )?;
    d.set_item("total_shard_disk_bytes", stats.total_shard_disk_bytes)?;
    d.set_item("index_bytes", stats.index_bytes)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (input_dir, output_dir, split="train", shard_mb=2048))]
fn pack_video<'py>(
    py: Python<'py>,
    input_dir: String,
    output_dir: String,
    split: &str,
    shard_mb: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let sp = Split::from_str_name(split);
    let cfg = WriterConfig {
        max_shard_bytes: shard_mb * 1024 * 1024,
        ..WriterConfig::default()
    };
    let stats = py
        .allow_threads(move || pack_video_mp4_dir(input_dir, output_dir, sp, cfg))
        .map_err(map_err)?;

    let d = PyDict::new(py);
    d.set_item("records_written", stats.records_written)?;
    d.set_item("streams_written", stats.streams_written)?;
    d.set_item("shard_count", stats.shard_count)?;
    d.set_item("total_shard_disk_bytes", stats.total_shard_disk_bytes)?;
    d.set_item("index_bytes", stats.index_bytes)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (datasets, batches, segment_length, validation=false, prefetch_depth=4))]
#[allow(clippy::type_complexity)]
fn start_multi_audio_pair_prefetcher(
    datasets: Vec<PyRef<'_, PySolidDataset>>,
    batches: Vec<(Vec<usize>, Vec<usize>, Vec<u64>, Vec<f32>)>,
    segment_length: usize,
    validation: bool,
    prefetch_depth: usize,
) -> PyResult<PyMultiAudioPairPrefetcher> {
    let rust_datasets: Arc<Vec<RustDataset>> =
        Arc::new(datasets.iter().map(|d| d.inner.clone()).collect());
    let hint = if validation {
        AccessHint::Validation
    } else {
        AccessHint::Training
    };
    let depth = prefetch_depth.clamp(1, 16);
    let (tx, rx) = bounded::<Result<MultiBatchResult, String>>(depth);

    thread::Builder::new()
        .name("solidset-multi-prefetch".into())
        .spawn(move || {
            for (ds_idxs, rec_idxs, starts, gains) in batches {
                let b = ds_idxs.len();
                let mut degraded = vec![0.0_f32; b * segment_length];
                let mut clean = vec![0.0_f32; b * segment_length];

                // Group items by dataset so each dataset executes ONE OS-batched read_batch!
                let mut per_ds: Vec<Vec<(usize, AudioPairRequest)>> =
                    vec![Vec::new(); rust_datasets.len()];
                let mut valid = true;
                for pos in 0..b {
                    let di = ds_idxs[pos];
                    if di >= rust_datasets.len() {
                        let _ = tx.send(Err(format!("invalid dataset index {di}")));
                        valid = false;
                        break;
                    }
                    per_ds[di].push((
                        pos,
                        AudioPairRequest {
                            record_idx: rec_idxs[pos],
                            crop_start: starts[pos],
                            segment_length,
                            gain: gains[pos],
                        },
                    ));
                }
                if !valid {
                    break;
                }

                // Execute each dataset's batch read & decode in parallel!
                let per_ds_results: Result<Vec<(Vec<usize>, solidset::AudioPairBatch)>, String> =
                    per_ds
                        .into_par_iter()
                        .enumerate()
                        .filter(|(_, items)| !items.is_empty())
                        .map(|(di, items)| {
                            let positions: Vec<usize> = items.iter().map(|(p, _)| *p).collect();
                            let reqs: Vec<AudioPairRequest> =
                                items.into_iter().map(|(_, r)| r).collect();
                            let batch = rust_datasets[di]
                                .read_audio_pair_batch_f32(&reqs, hint)
                                .map_err(|e| e.to_string())?;
                            Ok((positions, batch))
                        })
                        .collect();

                match per_ds_results {
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                    Ok(groups) => {
                        for (positions, sub_batch) in groups {
                            for (local_i, &dst_pos) in positions.iter().enumerate() {
                                let src_off = local_i * segment_length;
                                let dst_off = dst_pos * segment_length;
                                degraded[dst_off..dst_off + segment_length].copy_from_slice(
                                    &sub_batch.degraded[src_off..src_off + segment_length],
                                );
                                clean[dst_off..dst_off + segment_length].copy_from_slice(
                                    &sub_batch.clean[src_off..src_off + segment_length],
                                );
                            }
                        }
                        if tx
                            .send(Ok(MultiBatchResult {
                                batch_size: b,
                                segment_length,
                                degraded,
                                clean,
                                ds_indices: ds_idxs,
                                record_indices: rec_idxs,
                                crop_starts: starts,
                            }))
                            .is_err()
                        {
                            break;
                        }
                    }
                }
            }
        })
        .map_err(map_err)?;

    Ok(PyMultiAudioPairPrefetcher { rx: Some(rx) })
}

#[pyfunction]
#[pyo3(signature = (solid_dir, output_dir, verify_sha256=true))]
fn unpack_soundex<'py>(
    py: Python<'py>,
    solid_dir: String,
    output_dir: String,
    verify_sha256: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let stats = py
        .allow_threads(move || {
            unpack_soundex_processed(solid_dir, output_dir, verify_sha256, |_, _| {})
        })
        .map_err(map_err)?;
    let d = PyDict::new(py);
    d.set_item("records_unpacked", stats.records_unpacked)?;
    d.set_item("files_written", stats.files_written)?;
    d.set_item("sha256_verified_files", stats.sha256_verified_files)?;
    Ok(d)
}

#[pyfunction]
fn unpack_video<'py>(
    py: Python<'py>,
    solid_dir: String,
    output_dir: String,
) -> PyResult<Bound<'py, PyDict>> {
    let stats = py
        .allow_threads(move || unpack_video_mp4_dir(solid_dir, output_dir))
        .map_err(map_err)?;
    let d = PyDict::new(py);
    d.set_item("records_unpacked", stats.records_unpacked)?;
    d.set_item("files_written", stats.files_written)?;
    Ok(d)
}

#[pyfunction]
fn sample_weighted(
    record_indices: Vec<usize>,
    weights: Vec<f64>,
    num_samples: usize,
    seed: u64,
) -> Vec<usize> {
    sample_weighted_epoch(&record_indices, &weights, num_samples, seed)
}

#[pyfunction]
fn clone_file_cow(src: String, dst: String) -> PyResult<()> {
    rust_clone_file_cow(std::path::Path::new(&src), std::path::Path::new(&dst)).map_err(map_err)
}

#[pyfunction]
fn host_ram_bytes() -> u64 {
    rust_host_ram_bytes()
}

#[pymodule]
fn _solidset(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySolidDataset>()?;
    m.add_class::<PyAudioPairPrefetcher>()?;
    m.add_class::<PyMultiAudioPairPrefetcher>()?;
    m.add_function(wrap_pyfunction!(pack_soundex, m)?)?;
    m.add_function(wrap_pyfunction!(unpack_soundex, m)?)?;
    m.add_function(wrap_pyfunction!(pack_video, m)?)?;
    m.add_function(wrap_pyfunction!(unpack_video, m)?)?;
    m.add_function(wrap_pyfunction!(start_multi_audio_pair_prefetcher, m)?)?;
    m.add_function(wrap_pyfunction!(sample_weighted, m)?)?;
    m.add_function(wrap_pyfunction!(clone_file_cow, m)?)?;
    m.add_function(wrap_pyfunction!(host_ram_bytes, m)?)?;
    Ok(())
}

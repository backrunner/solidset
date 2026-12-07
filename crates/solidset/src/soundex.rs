use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use solidset_codec::{
    CompressionProfile, WavSamples, mux_video_packets_to_mp4, read_wav_file, write_wav_f32_file,
};
use solidset_format::{ColumnValues, Split};
use solidset_io::{AccessHint, IoConfig};
use solidset_pipeline::VideoSlice;

use crate::dataset::SolidDataset;
use crate::error::{Result, SolidSetError};
use crate::writer::{DatasetWriter, PreparedStream, RecordInput, WriteStats, WriterConfig};

#[derive(Debug, Clone)]
pub struct SoundExPackOptions {
    pub writer: WriterConfig,
    /// Optional cap on rows to pack (great for rapid benchmarks & smoke tests).
    pub max_rows: Option<usize>,
    /// Optional split filter (`Some("train")` etc.; `None` packs all splits).
    pub split_filter: Option<String>,
    /// Number of rows encoded in parallel per wave before sequential shard flush.
    pub parallel_chunk_rows: usize,
}

impl Default for SoundExPackOptions {
    fn default() -> Self {
        Self {
            writer: WriterConfig::default(),
            max_rows: None,
            split_filter: None,
            parallel_chunk_rows: 128,
        }
    }
}

#[derive(Debug, Clone)]
pub struct UnpackStats {
    pub records_unpacked: usize,
    pub files_written: usize,
    pub sha256_verified_files: usize,
}

struct ParsedSoundExRow {
    row_id: String,
    schema_version: i64,
    recipe_hash: String,
    catalog_sha256: String,
    split: Split,
    corpus: String,
    corpus_version: String,
    track_id: String,
    source_id: String,
    source_path: String,
    source_checksum: String,
    split_group: String,
    codec_id: String,
    codec: String,
    encoder: String,
    codec_mode: String,
    codec_setting: f64,
    codec_options: String,
    codec_weight: f64,
    channel_role: String,
    channel_weight: f64,
    sampling_weight: f64,
    sample_rate: i64,
    source_channels: i64,
    start_sample: i64,
    length_samples: i64,
    alignment_offset_samples: i64,
    residual_alignment_samples: i64,
    measured_cutoff_hz: f64,
    held_out: bool,
    genre: String,
    clean_path_rel: String,
    degraded_path_rel: String,
    clean_checksum: String,
    degraded_checksum: String,
    clean_path: PathBuf,
    degraded_path: PathBuf,
    source_metadata_json: Option<Vec<u8>>,
}

fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(hex_lower(&digest))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Packs a `../soundex/data/processed/*` version directory (containing `manifest.jsonl` + WAV pairs)
/// into a 100% bit-exact lossless SolidSet dataset using all CPU cores via Rayon.
///
/// Key optimizations:
/// - Encodes each `(clean, degraded)` pair as ONE joint `AudioF32PairFramed` stream:
///   2× fewer disk I/O requests per batch + cross-stream Shift-Split LPC8 compression!
/// - Preserves exact WAV RIFF/fmt/fact/PEAK headers in `extra_blob` so `unpack_soundex_processed`
///   restores **byte-for-byte SHA-256 identical** `.wav` files!
/// - Deduplicates `source_metadata` per unique `track_id` into the normalized Entity Table.
/// - Preserves `original_manifest_sha256`, `recipe.json`, `summary.json`, and `source-credits.json`.
pub fn pack_soundex_processed(
    manifest_or_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    opts: SoundExPackOptions,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<WriteStats> {
    let input = manifest_or_dir.as_ref();
    let (root, manifest_path) = if input.is_dir() {
        (input.to_path_buf(), input.join("manifest.jsonl"))
    } else {
        (
            input
                .parent()
                .ok_or_else(|| SolidSetError::Invalid("invalid manifest path".into()))?
                .to_path_buf(),
            input.to_path_buf(),
        )
    };

    let original_manifest_sha256 = sha256_file_hex(&manifest_path)?;

    let file = File::open(&manifest_path)?;
    let reader = BufReader::with_capacity(2 * 1024 * 1024, file);
    let mut rows: Vec<ParsedSoundExRow> = Vec::new();
    let mut seen_entity_keys = std::collections::HashSet::<String>::new();

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(trimmed)?;
        let split_str = v["split"].as_str().unwrap_or("other");
        if let Some(ref want) = opts.split_filter
            && split_str != want
        {
            continue;
        }

        let track_id = v["track_id"].as_str().unwrap_or("").to_owned();
        let genre = v
            .get("source_metadata")
            .and_then(|m| m.get("genre"))
            .and_then(|g| g.as_str())
            .unwrap_or("unlabeled")
            .to_owned();

        let source_metadata_json =
            if !track_id.is_empty() && seen_entity_keys.insert(track_id.clone()) {
                v.get("source_metadata")
                    .map(serde_json::to_vec)
                    .transpose()?
            } else {
                None
            };

        let clean_rel = v["clean_path"]
            .as_str()
            .ok_or_else(|| SolidSetError::Invalid("missing clean_path".into()))?
            .to_owned();
        let deg_rel = v["degraded_path"]
            .as_str()
            .ok_or_else(|| SolidSetError::Invalid("missing degraded_path".into()))?
            .to_owned();

        rows.push(ParsedSoundExRow {
            row_id: v["row_id"].as_str().unwrap_or("").to_owned(),
            schema_version: v["schema_version"].as_i64().unwrap_or(1),
            recipe_hash: v["recipe_hash"].as_str().unwrap_or("").to_owned(),
            catalog_sha256: v["catalog_sha256"].as_str().unwrap_or("").to_owned(),
            split: Split::from_str_name(split_str),
            corpus: v["corpus"].as_str().unwrap_or("").to_owned(),
            corpus_version: v["corpus_version"].as_str().unwrap_or("").to_owned(),
            track_id,
            source_id: v["source_id"].as_str().unwrap_or("").to_owned(),
            source_path: v["source_path"].as_str().unwrap_or("").to_owned(),
            source_checksum: v["source_checksum"].as_str().unwrap_or("").to_owned(),
            split_group: v["split_group"].as_str().unwrap_or("").to_owned(),
            codec_id: v["codec_id"].as_str().unwrap_or("").to_owned(),
            codec: v["codec"].as_str().unwrap_or("").to_owned(),
            encoder: v["encoder"].as_str().unwrap_or("").to_owned(),
            codec_mode: v["codec_mode"].as_str().unwrap_or("").to_owned(),
            codec_setting: v["codec_setting"].as_f64().unwrap_or(0.0),
            codec_options: v["codec_options"].as_str().unwrap_or("{}").to_owned(),
            codec_weight: v["codec_weight"].as_f64().unwrap_or(1.0),
            channel_role: v["channel_role"].as_str().unwrap_or("mono").to_owned(),
            channel_weight: v["channel_weight"].as_f64().unwrap_or(1.0),
            sampling_weight: v["sampling_weight"].as_f64().unwrap_or(1.0),
            sample_rate: v["sample_rate"].as_i64().unwrap_or(44100),
            source_channels: v["source_channels"].as_i64().unwrap_or(1),
            start_sample: v["start_sample"].as_i64().unwrap_or(0),
            length_samples: v["length_samples"].as_i64().unwrap_or(0),
            alignment_offset_samples: v["alignment_offset_samples"].as_i64().unwrap_or(0),
            residual_alignment_samples: v["residual_alignment_samples"].as_i64().unwrap_or(0),
            measured_cutoff_hz: v["measured_cutoff_hz"].as_f64().unwrap_or(0.0),
            held_out: v["held_out"].as_bool().unwrap_or(false),
            genre,
            clean_path: root.join(&clean_rel),
            degraded_path: root.join(&deg_rel),
            clean_path_rel: clean_rel,
            degraded_path_rel: deg_rel,
            clean_checksum: v["clean_checksum"].as_str().unwrap_or("").to_owned(),
            degraded_checksum: v["degraded_checksum"].as_str().unwrap_or("").to_owned(),
            source_metadata_json,
        });

        if let Some(cap) = opts.max_rows
            && rows.len() >= cap
        {
            break;
        }
    }

    if rows.is_empty() {
        return Err(SolidSetError::Invalid("no manifest rows matched".into()));
    }

    let total_rows = rows.len();
    let frame_units = opts.writer.audio_frame_units;
    let profile = opts.writer.profile;
    let mut writer = DatasetWriter::create(out_dir, opts.writer)?;

    let mut meta_obj = Map::new();
    meta_obj.insert(
        "format".into(),
        Value::String("soundex-processed-v2".into()),
    );
    meta_obj.insert(
        "original_manifest_sha256".into(),
        Value::String(original_manifest_sha256),
    );
    for aux in ["recipe.json", "summary.json", "source-credits.json"] {
        let p = root.join(aux);
        if p.is_file()
            && let Ok(txt) = std::fs::read_to_string(&p)
            && let Ok(parsed) = serde_json::from_str::<Value>(&txt)
        {
            meta_obj.insert(aux.trim_end_matches(".json").to_owned(), parsed);
        }
    }
    writer.set_dataset_meta_json(serde_json::to_vec(&Value::Object(meta_obj))?);

    // Complete column accumulators (100% lossless round-trip of manifest.jsonl).
    let mut col_row_id = Vec::with_capacity(total_rows);
    let mut col_schema_version = Vec::with_capacity(total_rows);
    let mut col_recipe_hash = Vec::with_capacity(total_rows);
    let mut col_catalog_sha256 = Vec::with_capacity(total_rows);
    let mut col_corpus = Vec::with_capacity(total_rows);
    let mut col_corpus_version = Vec::with_capacity(total_rows);
    let mut col_track_id = Vec::with_capacity(total_rows);
    let mut col_source_id = Vec::with_capacity(total_rows);
    let mut col_source_path = Vec::with_capacity(total_rows);
    let mut col_source_checksum = Vec::with_capacity(total_rows);
    let mut col_split_group = Vec::with_capacity(total_rows);
    let mut col_codec_id = Vec::with_capacity(total_rows);
    let mut col_codec = Vec::with_capacity(total_rows);
    let mut col_encoder = Vec::with_capacity(total_rows);
    let mut col_codec_mode = Vec::with_capacity(total_rows);
    let mut col_codec_setting = Vec::with_capacity(total_rows);
    let mut col_codec_options = Vec::with_capacity(total_rows);
    let mut col_codec_weight = Vec::with_capacity(total_rows);
    let mut col_channel_role = Vec::with_capacity(total_rows);
    let mut col_channel_weight = Vec::with_capacity(total_rows);
    let mut col_sampling_weight = Vec::with_capacity(total_rows);
    let mut col_sample_rate = Vec::with_capacity(total_rows);
    let mut col_source_channels = Vec::with_capacity(total_rows);
    let mut col_start_sample = Vec::with_capacity(total_rows);
    let mut col_length_samples = Vec::with_capacity(total_rows);
    let mut col_alignment_offset = Vec::with_capacity(total_rows);
    let mut col_residual_alignment = Vec::with_capacity(total_rows);
    let mut col_cutoff_hz = Vec::with_capacity(total_rows);
    let mut col_held_out = Vec::with_capacity(total_rows);
    let mut col_genre = Vec::with_capacity(total_rows);
    let mut col_clean_path = Vec::with_capacity(total_rows);
    let mut col_degraded_path = Vec::with_capacity(total_rows);
    let mut col_clean_sha = Vec::with_capacity(total_rows);
    let mut col_deg_sha = Vec::with_capacity(total_rows);

    let wave_size = opts.parallel_chunk_rows.max(1);
    let mut processed = 0usize;

    for chunk in rows.chunks(wave_size) {
        let encoded_wave: Result<Vec<Vec<PreparedStream>>> = chunk
            .par_iter()
            .map(|r| encode_soundex_pair_joint(r, frame_units, profile))
            .collect();
        let encoded_wave = encoded_wave?;

        for (r, streams) in chunk.iter().zip(encoded_wave) {
            writer.write_record(RecordInput {
                record_id: r.row_id.clone(),
                split: r.split,
                sampling_weight: r.sampling_weight as f32,
                entity_key: if r.track_id.is_empty() {
                    None
                } else {
                    Some(r.track_id.clone())
                },
                entity_metadata_json: r.source_metadata_json.clone(),
                streams,
            })?;

            col_row_id.push(r.row_id.clone());
            col_schema_version.push(r.schema_version);
            col_recipe_hash.push(r.recipe_hash.clone());
            col_catalog_sha256.push(r.catalog_sha256.clone());
            col_corpus.push(r.corpus.clone());
            col_corpus_version.push(r.corpus_version.clone());
            col_track_id.push(r.track_id.clone());
            col_source_id.push(r.source_id.clone());
            col_source_path.push(r.source_path.clone());
            col_source_checksum.push(r.source_checksum.clone());
            col_split_group.push(r.split_group.clone());
            col_codec_id.push(r.codec_id.clone());
            col_codec.push(r.codec.clone());
            col_encoder.push(r.encoder.clone());
            col_codec_mode.push(r.codec_mode.clone());
            col_codec_setting.push(r.codec_setting);
            col_codec_options.push(r.codec_options.clone());
            col_codec_weight.push(r.codec_weight);
            col_channel_role.push(r.channel_role.clone());
            col_channel_weight.push(r.channel_weight);
            col_sampling_weight.push(r.sampling_weight);
            col_sample_rate.push(r.sample_rate);
            col_source_channels.push(r.source_channels);
            col_start_sample.push(r.start_sample);
            col_length_samples.push(r.length_samples);
            col_alignment_offset.push(r.alignment_offset_samples);
            col_residual_alignment.push(r.residual_alignment_samples);
            col_cutoff_hz.push(r.measured_cutoff_hz);
            col_held_out.push(r.held_out);
            col_genre.push(r.genre.clone());
            col_clean_path.push(r.clean_path_rel.clone());
            col_degraded_path.push(r.degraded_path_rel.clone());
            col_clean_sha.push(r.clean_checksum.clone());
            col_deg_sha.push(r.degraded_checksum.clone());
        }

        processed += chunk.len();
        on_progress(processed, total_rows);
    }

    writer.add_column("row_id", ColumnValues::Str(col_row_id))?;
    writer.add_column("schema_version", ColumnValues::I64(col_schema_version))?;
    writer.add_column("recipe_hash", ColumnValues::Str(col_recipe_hash))?;
    writer.add_column("catalog_sha256", ColumnValues::Str(col_catalog_sha256))?;
    writer.add_column("corpus", ColumnValues::Str(col_corpus))?;
    writer.add_column("corpus_version", ColumnValues::Str(col_corpus_version))?;
    writer.add_column("track_id", ColumnValues::Str(col_track_id))?;
    writer.add_column("source_id", ColumnValues::Str(col_source_id))?;
    writer.add_column("source_path", ColumnValues::Str(col_source_path))?;
    writer.add_column("source_checksum", ColumnValues::Str(col_source_checksum))?;
    writer.add_column("split_group", ColumnValues::Str(col_split_group))?;
    writer.add_column("codec_id", ColumnValues::Str(col_codec_id))?;
    writer.add_column("codec", ColumnValues::Str(col_codec))?;
    writer.add_column("encoder", ColumnValues::Str(col_encoder))?;
    writer.add_column("codec_mode", ColumnValues::Str(col_codec_mode))?;
    writer.add_column("codec_setting", ColumnValues::F64(col_codec_setting))?;
    writer.add_column("codec_options", ColumnValues::Str(col_codec_options))?;
    writer.add_column("codec_weight", ColumnValues::F64(col_codec_weight))?;
    writer.add_column("channel_role", ColumnValues::Str(col_channel_role))?;
    writer.add_column("channel_weight", ColumnValues::F64(col_channel_weight))?;
    writer.add_column("sampling_weight", ColumnValues::F64(col_sampling_weight))?;
    writer.add_column("sample_rate", ColumnValues::I64(col_sample_rate))?;
    writer.add_column("source_channels", ColumnValues::I64(col_source_channels))?;
    writer.add_column("start_sample", ColumnValues::I64(col_start_sample))?;
    writer.add_column("length_samples", ColumnValues::I64(col_length_samples))?;
    writer.add_column(
        "alignment_offset_samples",
        ColumnValues::I64(col_alignment_offset),
    )?;
    writer.add_column(
        "residual_alignment_samples",
        ColumnValues::I64(col_residual_alignment),
    )?;
    writer.add_column("measured_cutoff_hz", ColumnValues::F64(col_cutoff_hz))?;
    writer.add_column("held_out", ColumnValues::Bool(col_held_out))?;
    writer.add_column("genre", ColumnValues::Str(col_genre))?;
    writer.add_column("clean_path", ColumnValues::Str(col_clean_path))?;
    writer.add_column("degraded_path", ColumnValues::Str(col_degraded_path))?;
    writer.add_column("clean_checksum", ColumnValues::Str(col_clean_sha))?;
    writer.add_column("degraded_checksum", ColumnValues::Str(col_deg_sha))?;

    writer.finish()
}

fn encode_soundex_pair_joint(
    row: &ParsedSoundExRow,
    frame_units: usize,
    profile: CompressionProfile,
) -> Result<Vec<PreparedStream>> {
    let deg_wav = read_wav_file(&row.degraded_path)?;
    let clean_wav = read_wav_file(&row.clean_path)?;

    match (clean_wav.samples, deg_wav.samples) {
        (WavSamples::F32(clean), WavSamples::F32(degraded))
            if clean.len() == degraded.len()
                && clean_wav.sample_rate == deg_wav.sample_rate
                && clean_wav.channels == deg_wav.channels =>
        {
            let pair = PreparedStream::from_audio_f32_pair(
                "pair",
                &clean,
                &degraded,
                clean_wav.sample_rate,
                clean_wav.channels as u32,
                frame_units,
                profile,
                clean_wav.framing,
                deg_wav.framing,
            )?;
            Ok(vec![pair])
        }
        (c_samp, d_samp) => {
            // Heterogeneous fallback: store as two separate streams.
            let s_deg = match d_samp {
                WavSamples::F32(s) => PreparedStream::from_audio_f32(
                    "degraded",
                    &s,
                    deg_wav.sample_rate,
                    deg_wav.channels as u32,
                    frame_units,
                    profile,
                )?,
                WavSamples::I16(s) => PreparedStream::from_audio_i16(
                    "degraded",
                    &s,
                    deg_wav.sample_rate,
                    deg_wav.channels as u32,
                    frame_units,
                    profile,
                )?,
            };
            let s_clean = match c_samp {
                WavSamples::F32(s) => PreparedStream::from_audio_f32(
                    "clean",
                    &s,
                    clean_wav.sample_rate,
                    clean_wav.channels as u32,
                    frame_units,
                    profile,
                )?,
                WavSamples::I16(s) => PreparedStream::from_audio_i16(
                    "clean",
                    &s,
                    clean_wav.sample_rate,
                    clean_wav.channels as u32,
                    frame_units,
                    profile,
                )?,
            };
            Ok(vec![s_deg, s_clean])
        }
    }
}

/// Restores a complete SoundEx processed directory from a SolidSet archive:
/// - Reconstructs **byte-for-byte SHA-256 identical** `audio/{split}/*_{clean,degraded}.wav` files!
/// - Reconstructs `manifest.jsonl` (including deduplicated `source_metadata` per `track_id`).
/// - Restores `recipe.json`, `summary.json`, and `source-credits.json`.
/// - Optionally verifies every unpacked `.wav` file's SHA-256 against `clean_checksum`/`degraded_checksum`!
pub fn unpack_soundex_processed(
    solid_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    verify_sha256: bool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<UnpackStats> {
    let ds = SolidDataset::open_with_config(solid_dir, IoConfig::default(), true)?;
    let out_root = out_dir.as_ref();
    std::fs::create_dir_all(out_root)?;

    let idx = ds.index();
    let total = ds.len();

    // 1. Restore auxiliary JSON artifacts (recipe.json, summary.json, source-credits.json).
    if let Some(meta_bytes) = idx.read_dataset_meta_json()?
        && let Ok(Value::Object(map)) = serde_json::from_slice::<Value>(&meta_bytes)
    {
        for key in ["recipe", "summary", "source-credits"] {
            if let Some(val) = map.get(key) {
                let txt = serde_json::to_string_pretty(val)? + "\n";
                std::fs::write(out_root.join(format!("{key}.json")), txt)?;
            }
        }
    }

    // Pre-create split audio directories.
    for sp in ["train", "validation", "test"] {
        std::fs::create_dir_all(out_root.join("audio").join(sp))?;
    }

    // Pre-decompress normalized entity blobs (`source_metadata` per unique track) once into RAM!
    let entity_count = idx.entity_count();
    let mut entity_values: Vec<Option<Value>> = Vec::with_capacity(entity_count);
    for e_idx in 0..entity_count {
        let val = idx
            .read_entity_blob(e_idx as u32)?
            .map(|b| serde_json::from_slice::<Value>(&b))
            .transpose()?;
        entity_values.push(val);
    }

    // 2. Unpack all WAV pairs in parallel waves and verify SHA-256 checksums!
    let mut files_written = 0usize;
    let mut sha256_verified = 0usize;
    let wave = 128usize;

    for start in (0..total).step_by(wave) {
        let end = (start + wave).min(total);
        let wave_results: Result<Vec<(usize, usize)>> = (start..end)
            .into_par_iter()
            .map(|r_idx| -> Result<(usize, usize)> {
                let rec = &idx.records()[r_idx];
                let split_str = Split::from_u8(rec.split)
                    .map(|s| s.as_str())
                    .unwrap_or("other");
                let row_id = idx.column_str("row_id", r_idx).unwrap_or("");
                let clean_rel = idx
                    .column_str("clean_path", r_idx)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("audio/{split_str}/{row_id}_clean.wav"));
                let deg_rel = idx
                    .column_str("degraded_path", r_idx)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("audio/{split_str}/{row_id}_degraded.wav"));

                let clean_out = out_root.join(&clean_rel);
                let deg_out = out_root.join(&deg_rel);

                let unpacked = ds.reader().read_audio_pair_full_for_unpack(r_idx)?;
                let (c_fr, d_fr) = match &unpacked.extra {
                    Some(ex) => (Some(&ex.clean_framing), Some(&ex.degraded_framing)),
                    None => (None, None),
                };

                write_wav_f32_file(
                    &clean_out,
                    &unpacked.clean,
                    unpacked.sample_rate,
                    unpacked.channels,
                    c_fr,
                )?;
                write_wav_f32_file(
                    &deg_out,
                    &unpacked.degraded,
                    unpacked.sample_rate,
                    unpacked.channels,
                    d_fr,
                )?;

                let mut verified = 0usize;
                if verify_sha256 {
                    if let Some(exp_c) = idx.column_str("clean_checksum", r_idx)
                        && exp_c.len() == 64
                    {
                        let got_c = sha256_file_hex(&clean_out)?;
                        if got_c != exp_c {
                            return Err(SolidSetError::Invalid(format!(
                                "SHA-256 mismatch on unpacked {clean_rel}: expected {exp_c}, got {got_c}"
                            )));
                        }
                        verified += 1;
                    }
                    if let Some(exp_d) = idx.column_str("degraded_checksum", r_idx)
                        && exp_d.len() == 64
                    {
                        let got_d = sha256_file_hex(&deg_out)?;
                        if got_d != exp_d {
                            return Err(SolidSetError::Invalid(format!(
                                "SHA-256 mismatch on unpacked {deg_rel}: expected {exp_d}, got {got_d}"
                            )));
                        }
                        verified += 1;
                    }
                }
                Ok((2, verified))
            })
            .collect();

        for (fw, vf) in wave_results? {
            files_written += fw;
            sha256_verified += vf;
        }
        on_progress(end, total);
    }

    // 3. Reconstruct complete manifest.jsonl sequentially.
    let manifest_file = File::create(out_root.join("manifest.jsonl"))?;
    let mut mw = BufWriter::with_capacity(2 * 1024 * 1024, manifest_file);
    for r_idx in 0..total {
        let rec = &idx.records()[r_idx];
        let split_str = Split::from_u8(rec.split)
            .map(|s| s.as_str())
            .unwrap_or("other");
        let row_id = idx.column_str("row_id", r_idx).unwrap_or("");
        let mut obj = Map::new();
        obj.insert(
            "alignment_offset_samples".into(),
            Value::from(
                idx.column_i64("alignment_offset_samples", r_idx)
                    .unwrap_or(0),
            ),
        );
        if let Some(cs) = idx.column_str("catalog_sha256", r_idx)
            && !cs.is_empty()
        {
            obj.insert("catalog_sha256".into(), Value::from(cs));
        }
        obj.insert(
            "channel_role".into(),
            Value::from(idx.column_str("channel_role", r_idx).unwrap_or("mono")),
        );
        obj.insert(
            "channel_weight".into(),
            Value::from(idx.column_f64("channel_weight", r_idx).unwrap_or(1.0)),
        );
        obj.insert(
            "clean_checksum".into(),
            Value::from(idx.column_str("clean_checksum", r_idx).unwrap_or("")),
        );
        obj.insert(
            "clean_path".into(),
            Value::from(
                idx.column_str("clean_path", r_idx)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("audio/{split_str}/{row_id}_clean.wav")),
            ),
        );
        obj.insert(
            "codec".into(),
            Value::from(idx.column_str("codec", r_idx).unwrap_or("")),
        );
        obj.insert(
            "codec_id".into(),
            Value::from(idx.column_str("codec_id", r_idx).unwrap_or("")),
        );
        obj.insert(
            "codec_mode".into(),
            Value::from(idx.column_str("codec_mode", r_idx).unwrap_or("")),
        );
        obj.insert(
            "codec_options".into(),
            Value::from(idx.column_str("codec_options", r_idx).unwrap_or("{}")),
        );
        obj.insert(
            "codec_setting".into(),
            Value::from(idx.column_f64("codec_setting", r_idx).unwrap_or(0.0)),
        );
        obj.insert(
            "codec_weight".into(),
            Value::from(idx.column_f64("codec_weight", r_idx).unwrap_or(1.0)),
        );
        obj.insert(
            "corpus".into(),
            Value::from(idx.column_str("corpus", r_idx).unwrap_or("")),
        );
        obj.insert(
            "corpus_version".into(),
            Value::from(idx.column_str("corpus_version", r_idx).unwrap_or("")),
        );
        obj.insert(
            "degraded_checksum".into(),
            Value::from(idx.column_str("degraded_checksum", r_idx).unwrap_or("")),
        );
        obj.insert(
            "degraded_path".into(),
            Value::from(
                idx.column_str("degraded_path", r_idx)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("audio/{split_str}/{row_id}_degraded.wav")),
            ),
        );
        obj.insert(
            "encoder".into(),
            Value::from(idx.column_str("encoder", r_idx).unwrap_or("")),
        );
        obj.insert(
            "held_out".into(),
            Value::from(idx.column_bool("held_out", r_idx).unwrap_or(false)),
        );
        obj.insert(
            "length_samples".into(),
            Value::from(idx.column_i64("length_samples", r_idx).unwrap_or(0)),
        );
        obj.insert(
            "measured_cutoff_hz".into(),
            Value::from(idx.column_f64("measured_cutoff_hz", r_idx).unwrap_or(0.0)),
        );
        obj.insert(
            "recipe_hash".into(),
            Value::from(idx.column_str("recipe_hash", r_idx).unwrap_or("")),
        );
        obj.insert(
            "residual_alignment_samples".into(),
            Value::from(
                idx.column_i64("residual_alignment_samples", r_idx)
                    .unwrap_or(0),
            ),
        );
        obj.insert("row_id".into(), Value::from(row_id));
        obj.insert(
            "sample_rate".into(),
            Value::from(idx.column_i64("sample_rate", r_idx).unwrap_or(44100)),
        );
        obj.insert(
            "sampling_weight".into(),
            Value::from(idx.column_f64("sampling_weight", r_idx).unwrap_or(1.0)),
        );
        obj.insert(
            "schema_version".into(),
            Value::from(idx.column_i64("schema_version", r_idx).unwrap_or(1)),
        );
        obj.insert(
            "source_channels".into(),
            Value::from(idx.column_i64("source_channels", r_idx).unwrap_or(1)),
        );
        obj.insert(
            "source_checksum".into(),
            Value::from(idx.column_str("source_checksum", r_idx).unwrap_or("")),
        );
        obj.insert(
            "source_id".into(),
            Value::from(idx.column_str("source_id", r_idx).unwrap_or("")),
        );
        if rec.entity_idx != u32::MAX
            && let Some(Some(meta_val)) = entity_values.get(rec.entity_idx as usize)
        {
            obj.insert("source_metadata".into(), meta_val.clone());
        }
        obj.insert(
            "source_path".into(),
            Value::from(idx.column_str("source_path", r_idx).unwrap_or("")),
        );
        obj.insert("split".into(), Value::from(split_str));
        obj.insert(
            "split_group".into(),
            Value::from(idx.column_str("split_group", r_idx).unwrap_or("")),
        );
        obj.insert(
            "start_sample".into(),
            Value::from(idx.column_i64("start_sample", r_idx).unwrap_or(0)),
        );
        obj.insert(
            "track_id".into(),
            Value::from(idx.column_str("track_id", r_idx).unwrap_or("")),
        );

        serde_json::to_writer(&mut mw, &Value::Object(obj))?;
        mw.write_all(b"\n")?;
    }
    mw.flush()?;

    Ok(UnpackStats {
        records_unpacked: total,
        files_written: files_written + 1,
        sha256_verified_files: sha256_verified,
    })
}

/// Packs a directory of `.mp4` / `.mov` files into a 100% bit-exact lossless GOP-indexed SolidSet.
pub fn pack_video_mp4_dir(
    input_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    split: Split,
    cfg: WriterConfig,
) -> Result<WriteStats> {
    let mut mp4_paths: Vec<PathBuf> = std::fs::read_dir(input_dir.as_ref())?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .map(|s| matches!(s.to_ascii_lowercase().as_str(), "mp4" | "mov" | "m4v"))
                .unwrap_or(false)
        })
        .collect();
    mp4_paths.sort();

    if mp4_paths.is_empty() {
        return Err(SolidSetError::Invalid("no mp4/mov files found".into()));
    }

    let mut writer = DatasetWriter::create(out_dir, cfg)?;
    let mut filenames = Vec::with_capacity(mp4_paths.len());

    for path in &mp4_paths {
        let bytes = std::fs::read(path)?;
        let stem = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let filename = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let stream = PreparedStream::from_mp4_bytes("video", &bytes)?;
        writer.write_record(RecordInput {
            record_id: stem,
            split,
            sampling_weight: 1.0,
            entity_key: None,
            entity_metadata_json: None,
            streams: vec![stream],
        })?;
        filenames.push(filename);
    }

    writer.add_column("filename", ColumnValues::Str(filenames))?;
    writer.finish()
}

/// Unpacks all lossless GOP-indexed video records from a SolidSet back into playable `.mp4` files
/// with 100% bit-exact original video bitstreams (zero re-encoding).
pub fn unpack_video_mp4_dir(
    solid_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
) -> Result<UnpackStats> {
    let ds = SolidDataset::open_with_config(solid_dir, IoConfig::default(), true)?;
    let out_root = out_dir.as_ref();
    std::fs::create_dir_all(out_root)?;
    let idx = ds.index();
    let total = ds.len();

    let mut written = 0usize;
    for r_idx in 0..total {
        let rec = &idx.records()[r_idx];
        let Some(st) = idx.find_stream(rec, "video") else {
            continue;
        };
        let filename = idx
            .column_str("filename", r_idx)
            .map(str::to_owned)
            .unwrap_or_else(|| format!("{}.mp4", idx.get_string(rec.record_id_str_id)));
        match ds.read_video_slice(
            r_idx,
            "video",
            0,
            st.total_units as u32,
            AccessHint::Validation,
        )? {
            VideoSlice::Bitstream { extra, packets, .. } => {
                let mp4_bytes = mux_video_packets_to_mp4(&extra, &packets);
                std::fs::write(out_root.join(filename), mp4_bytes)?;
                written += 1;
            }
            VideoSlice::RawU8 { .. } => {
                return Err(SolidSetError::Invalid(
                    "unpack_video_mp4_dir only supports VideoGopBitstream records".into(),
                ));
            }
        }
    }

    Ok(UnpackStats {
        records_unpacked: total,
        files_written: written,
        sha256_verified_files: 0,
    })
}

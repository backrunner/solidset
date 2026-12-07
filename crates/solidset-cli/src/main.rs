use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use solidset::{
    AccessHint, AudioPairRequest, CompressionProfile, IoConfig, IoMode, SolidDataset,
    SoundExPackOptions, Split, WriterConfig, pack_soundex_processed, pack_video_mp4_dir,
    unpack_soundex_processed, unpack_video_mp4_dir,
};

#[derive(Parser)]
#[command(
    name = "solidset",
    version,
    about = "Lossless, training-native solid audio/video dataset packer and benchmark CLI"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum ProfileArg {
    Fast,
    Balanced,
    Max,
}

impl From<ProfileArg> for CompressionProfile {
    fn from(v: ProfileArg) -> Self {
        match v {
            ProfileArg::Fast => CompressionProfile::Fast,
            ProfileArg::Balanced => CompressionProfile::Balanced,
            ProfileArg::Max => CompressionProfile::Max,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum IoModeArg {
    Auto,
    Mmap,
    Pread,
    Direct,
    UringBuffered,
    UringDirect,
}

impl From<IoModeArg> for IoMode {
    fn from(v: IoModeArg) -> Self {
        match v {
            IoModeArg::Auto => IoMode::Auto,
            IoModeArg::Mmap => IoMode::Mmap,
            IoModeArg::Pread => IoMode::Pread,
            IoModeArg::Direct => IoMode::Direct,
            IoModeArg::UringBuffered => IoMode::IoUringBuffered,
            IoModeArg::UringDirect => IoMode::IoUringDirect,
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Pack a SoundEx processed directory (manifest.jsonl + clean/degraded WAVs) losslessly.
    PackSoundex {
        /// Path to processed version directory or manifest.jsonl.
        input: PathBuf,
        /// Output directory for SolidSet (.sset shards + meta.sidx).
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, value_enum, default_value = "balanced")]
        profile: ProfileArg,
        /// Audio sub-frame size in samples (default 8192 ≈ 185 ms @ 44.1 kHz).
        #[arg(long, default_value_t = 8192)]
        frame_samples: usize,
        /// Maximum shard size in MiB (default 2048).
        #[arg(long, default_value_t = 2048)]
        shard_mb: u64,
        /// Optional maximum row count (for fast smoke tests / subset benchmarks).
        #[arg(long)]
        max_rows: Option<usize>,
        /// Optional split filter (train / validation / test).
        #[arg(long)]
        split: Option<String>,
        /// Rows encoded in parallel per wave.
        #[arg(long, default_value_t = 128)]
        wave_rows: usize,
    },

    /// Pack a directory of MP4/MOV video files into a lossless GOP-indexed SolidSet.
    PackVideo {
        input_dir: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "train")]
        split: String,
        #[arg(long, default_value_t = 2048)]
        shard_mb: u64,
    },

    /// Restore a SoundEx processed directory (WAVs + manifest.jsonl + recipe/summary) byte-identically.
    UnpackSoundex {
        /// SolidSet dataset directory.
        dataset: PathBuf,
        /// Target output directory for restored WAVs and manifest.jsonl.
        #[arg(short, long)]
        output: PathBuf,
        /// Skip per-file SHA-256 checksum verification after writing WAVs.
        #[arg(long)]
        no_verify_sha256: bool,
    },

    /// Restore playable bit-exact MP4 video files from a lossless GOP-indexed SolidSet.
    UnpackVideo {
        dataset: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Inspect metadata, compression ratios, shards, and OS backend of a SolidSet dataset.
    Inspect {
        dataset: PathBuf,
        #[arg(long)]
        verify_index: bool,
    },

    /// Perform full bit-exact BLAKE3 lossless verification across records & streams.
    Verify {
        dataset: PathBuf,
        #[arg(long)]
        max_records: Option<usize>,
    },

    /// Benchmark random cropped training & validation throughput on a SolidSet audio-pair dataset.
    Bench {
        dataset: PathBuf,
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        #[arg(long, default_value_t = 100)]
        batches: usize,
        #[arg(long, default_value_t = 88200)]
        segment_length: usize,
        #[arg(long, value_enum, default_value = "auto")]
        io_mode: IoModeArg,
        #[arg(long, default_value_t = 4)]
        prefetch: usize,
        #[arg(long)]
        validation: bool,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

fn fmt_bytes(b: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if b as f64 >= GIB {
        format!("{:.2} GiB", b as f64 / GIB)
    } else if b as f64 >= MIB {
        format!("{:.2} MiB", b as f64 / MIB)
    } else {
        format!("{:.1} KiB", b as f64 / 1024.0)
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::PackSoundex {
            input,
            output,
            profile,
            frame_samples,
            shard_mb,
            max_rows,
            split,
            wave_rows,
        } => {
            let t0 = Instant::now();
            let opts = SoundExPackOptions {
                writer: WriterConfig {
                    max_shard_bytes: shard_mb * 1024 * 1024,
                    audio_frame_units: frame_samples,
                    profile: profile.into(),
                    deduplicate_streams: true,
                    preallocate_shards: true,
                },
                max_rows,
                split_filter: split,
                parallel_chunk_rows: wave_rows,
            };
            let mut last_report = Instant::now();
            let stats = pack_soundex_processed(&input, &output, opts, |done, total| {
                if done == total || last_report.elapsed().as_secs_f64() >= 1.5 {
                    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
                    eprintln!(
                        "  packed {done}/{total} rows ({:.1} rows/s)",
                        done as f64 / elapsed
                    );
                    last_report = Instant::now();
                }
            })?;
            let dt = t0.elapsed().as_secs_f64();
            let total_disk = stats.total_shard_disk_bytes + stats.index_bytes;
            let ratio = stats.total_uncompressed_bytes as f64 / total_disk.max(1) as f64;
            println!("SolidSet pack complete in {dt:.2}s:");
            println!("  output:        {}", output.display());
            println!(
                "  records:       {} ({} streams, {} deduplicated)",
                stats.records_written, stats.streams_written, stats.deduplicated_streams
            );
            println!("  shards:        {}", stats.shard_count);
            println!(
                "  raw audio:     {}",
                fmt_bytes(stats.total_uncompressed_bytes)
            );
            println!(
                "  shards disk:   {}",
                fmt_bytes(stats.total_shard_disk_bytes)
            );
            println!("  meta.sidx:     {}", fmt_bytes(stats.index_bytes));
            println!(
                "  total ratio:   {ratio:.2}x ({:.1}% of raw audio)",
                100.0 / ratio
            );
        }

        Command::PackVideo {
            input_dir,
            output,
            split,
            shard_mb,
        } => {
            let t0 = Instant::now();
            let cfg = WriterConfig {
                max_shard_bytes: shard_mb * 1024 * 1024,
                ..WriterConfig::default()
            };
            let stats = pack_video_mp4_dir(&input_dir, &output, Split::from_str_name(&split), cfg)?;
            println!(
                "Packed {} lossless GOP-indexed videos in {:.2}s (shards={}, disk={}, meta.sidx={})",
                stats.records_written,
                t0.elapsed().as_secs_f64(),
                stats.shard_count,
                fmt_bytes(stats.total_shard_disk_bytes),
                fmt_bytes(stats.index_bytes)
            );
        }

        Command::UnpackSoundex {
            dataset,
            output,
            no_verify_sha256,
        } => {
            let t0 = Instant::now();
            let mut last_report = Instant::now();
            let stats =
                unpack_soundex_processed(&dataset, &output, !no_verify_sha256, |done, total| {
                    if done == total || last_report.elapsed().as_secs_f64() >= 1.5 {
                        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
                        eprintln!(
                            "  unpacked {done}/{total} rows ({:.1} rows/s)",
                            done as f64 / elapsed
                        );
                        last_report = Instant::now();
                    }
                })?;
            println!(
                "Restored {} SoundEx records ({} files, {} WAV SHA-256 verified) to {} in {:.2}s",
                stats.records_unpacked,
                stats.files_written,
                stats.sha256_verified_files,
                output.display(),
                t0.elapsed().as_secs_f64()
            );
        }

        Command::UnpackVideo { dataset, output } => {
            let t0 = Instant::now();
            let stats = unpack_video_mp4_dir(&dataset, &output)?;
            println!(
                "Restored {} playable MP4 files to {} in {:.2}s",
                stats.files_written,
                output.display(),
                t0.elapsed().as_secs_f64()
            );
        }

        Command::Inspect {
            dataset,
            verify_index,
        } => {
            let t0 = Instant::now();
            let ds = SolidDataset::open_with_config(&dataset, IoConfig::default(), verify_index)?;
            let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let s = ds.summary();
            println!("SolidSet Dataset: {}", s.root.display());
            println!(
                "  open latency:  {open_ms:.2} ms (backend={})",
                s.backend_name
            );
            println!(
                "  records:       {} (train={}, val={}, test={})",
                s.records, s.train_records, s.validation_records, s.test_records
            );
            println!(
                "  streams:       {} | shards: {} | entities: {}",
                s.streams, s.shards, s.entities
            );
            println!("  raw bytes:     {}", fmt_bytes(s.uncompressed_bytes));
            println!(
                "  disk bytes:    {} shards + {} meta.sidx = {}",
                fmt_bytes(s.shard_disk_bytes),
                fmt_bytes(s.index_bytes),
                fmt_bytes(s.shard_disk_bytes + s.index_bytes)
            );
            println!(
                "  overall ratio: {:.2}x ({:.1}%)",
                s.compression_ratio,
                100.0 / s.compression_ratio
            );
            println!("  columns ({}):  {}", s.columns.len(), s.columns.join(", "));
        }

        Command::Verify {
            dataset,
            max_records,
        } => {
            let t0 = Instant::now();
            let ds = SolidDataset::open_with_config(&dataset, IoConfig::default(), true)?;
            let (recs, streams) = ds.verify_lossless(max_records)?;
            println!(
                "VERIFIED 100% BIT-EXACT LOSSLESS: {recs} records / {streams} streams matched BLAKE3 in {:.2}s",
                t0.elapsed().as_secs_f64()
            );
        }

        Command::Bench {
            dataset,
            batch_size,
            batches,
            segment_length,
            io_mode,
            prefetch,
            validation,
            seed,
        } => {
            let t_open = Instant::now();
            let cfg = IoConfig {
                mode: io_mode.into(),
                queue_depth: 128,
                isolate_validation_cache: true,
            };
            let ds = SolidDataset::open_with_config(&dataset, cfg, false)?;
            let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

            let hint = if validation {
                AccessHint::Validation
            } else {
                AccessHint::Training
            };
            let target_split = if validation {
                Split::Validation
            } else {
                Split::Train
            };
            let mut indices = ds.split_indices(target_split);
            if indices.is_empty() {
                indices = (0..ds.len()).collect();
            }

            let mut rng = StdRng::seed_from_u64(seed);
            let mut plan = Vec::with_capacity(batches);
            for _ in 0..batches {
                let mut b = Vec::with_capacity(batch_size);
                for _ in 0..batch_size {
                    let r_idx = indices[rng.random_range(0..indices.len())];
                    let rec = &ds.index().records()[r_idx];
                    let len = ds
                        .index()
                        .find_stream(rec, "pair")
                        .or_else(|| ds.index().find_stream(rec, "clean"))
                        .map(|s| s.total_units)
                        .unwrap_or(segment_length as u64);
                    let max_start = len.saturating_sub(segment_length as u64);
                    let crop_start = if validation {
                        max_start / 2
                    } else if max_start > 0 {
                        rng.random_range(0..=max_start)
                    } else {
                        0
                    };
                    b.push(AudioPairRequest {
                        record_idx: r_idx,
                        crop_start,
                        segment_length,
                        gain: if validation { 1.0 } else { 0.85 },
                    });
                }
                plan.push(b);
            }

            let total_pairs = batches * batch_size;
            let delivered_bytes = (total_pairs as u64) * (segment_length as u64) * 2 * 4;

            let t0 = Instant::now();
            let pf = ds.prefetch_audio_pair_batches(plan, hint, prefetch);
            let mut checksum_acc = 0.0_f64;
            for batch_res in pf {
                let batch = batch_res?;
                checksum_acc += batch.clean.first().copied().unwrap_or(0.0) as f64;
            }
            let dt = t0.elapsed().as_secs_f64();
            let pairs_per_s = total_pairs as f64 / dt;
            let mb_per_s = (delivered_bytes as f64 / 1e6) / dt;
            println!(
                "SolidSet Bench [backend={}, open={open_ms:.2}ms, hint={hint:?}]:",
                ds.backend_name()
            );
            println!(
                "  {batches} batches x {batch_size} ({total_pairs} pairs, seg={segment_length}) in {dt:.3}s"
            );
            println!(
                "  Throughput: {pairs_per_s:.1} pairs/s | {mb_per_s:.1} MB/s delivered f32 (sink={checksum_acc:.4})"
            );
        }
    }
    Ok(())
}

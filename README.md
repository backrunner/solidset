# SolidSet

**SolidSet** is a 100% bit-exact lossless, training-native solid audio/video dataset container and OS-specialized I/O engine written in Rust, with native Rust and seamless drop-in Python / PyTorch APIs.

Built for high-throughput audio and video deep learning (with an extensible multimodal wire schema for future image/text modalities), SolidSet eliminates small-file filesystem thrashing, cuts storage footprint by **>2× losslessly**, accelerates both training and validation throughput by **4×–70×**, and supports **byte-for-byte SHA-256 identical unpacking** back to original files.

## Architecture

```text
dataset_dir/
├── meta.sidx        # Zero-copy mmap columnar index, sub-frame / GOP seek tables, deduplicated entity metadata
├── shard_0000.sset  # Immutable 16 KiB-superblock / 4 KiB-block aligned solid data shard
└── shard_0001.sset
```

### Core Engineering Pillars
1. **100% Bit-Exact Lossless Audio & Video Codecs (`solidset-codec`)**
   - **SIMD Kernels (`simd.rs`)**: ARM64 NEON (`std::arch::aarch64`) & x86-64 AVX2 (`std::arch::x86_64`) accelerated gain scaling, `i32 -> f32` scaled conversion, and 4-way unrolled autocorrelation.
   - **Adaptive Levinson-Durbin LPC + Exact IEEE-754 Shift-Split + Partitioned Golomb-Rice (`lpc.rs`, `rice.rs`)**:
     - Auto-detects exact `int16 / 32768`, exact Mid/Side `(int17 / 32768) · (1/√2)`, and exact `int24 / 8388608` sub-frames.
     - For general `float32` waveforms, **Exact Shift-Split** projects normal floats onto a linear 24-bit fixed-point grid (eliminating zero-crossing & power-of-2 exponent discontinuities), compresses via Order-8 Adaptive LPC + 128-sample Partitioned Golomb-Rice, and bit-packs only the minimal shifted-out mantissa tail (~2.5 bits/sample) — preserving every IEEE-754 bit pattern (`-0.0`, subnormals, exact mantissa).
   - **Joint Paired Sub-Frames (`CodecId::AudioF32PairFramed`)**: Co-packs `(clean, degraded)` into ONE self-contained sub-frame with cross-stream predictive decorrelation (`diff_q = q_d - align(clean)`), cutting disk I/O requests in half and shrinking `degraded` by 17%–21% losslessly.
   - **Exact WAV Framing Preservation (`wav.rs`)**: Captures original RIFF/fmt/fact/PEAK headers so `unpack-soundex` restores **byte-for-byte SHA-256 identical `.wav` files**.
   - **Video (`VideoGopBitstream` / `VideoRawLosslessGop`)**: Pure-Rust MP4/ISOBMFF lossless GOP demuxer + re-muxer (zero re-encoding, O(1) keyframe-aligned GOP pushdown) and short-GOP temporal-delta lossless raw frame codec.
   - **Logical BLAKE3 Stream Deduplication** & **Normalized Entity Metadata Tables** (collapsing duplicated JSONL metadata >100×).
2. **OS-Native Filesystem & Storage Engines (`solidset-io`)**
   - **macOS (APFS / XNU / Apple Silicon)**: 16 KiB VM page alignment, `fcntl(F_PREALLOCATE, F_ALLOCATECONTIG)` contiguous extent preallocation, APFS `clonefile(2)` zero-copy CoW snapshots, bounded parallel `pread` pool / `mmap + F_RDADVISE`, and dedicated `F_NOCACHE` FD isolation for validation so periodic validation never evicts hot training pages from UBC.
   - **Linux (ext4 / XFS / Btrfs / NVMe)**: `fallocate` extent preallocation, `ioctl(FICLONE)` reflink snapshots, `MADV_HUGEPAGE` (THP) on `meta.sidx`, native **`io_uring`** (`IOSQE_FIXED_FILE` registered descriptors, batched SQ submission, automatic buffered vs 4 KiB aligned `O_DIRECT` bypass), and `POSIX_FADV_WILLNEED` / `POSIX_FADV_DONTNEED` cache isolation.
3. **Zero-Allocation GIL-Free Async Prefetch Pipeline (`solidset-pipeline` + `solidset-py`)**
   - Single-process multi-threaded Rust lookahead prefetcher decoding directly into pre-allocated contiguous `[B, L]` batch buffers (supporting single datasets, `Subset`, and multi-corpus `ConcatDataset` + `WeightedRandomSampler`).

## Production Results (`../soundex` Full 110 GB `data/processed`, Apple M5 Max APFS NVMe)

| Dataset / Metric | Before (Loose float32 WAV + JSONL) | After (**SolidSet v3**, 100% Bit-Exact) | Gain |
| :--- | :---: | :---: | :---: |
| **`music_library` (86,086 pairs)** | 90 GB (172,172 WAVs + 570 MB JSONL) | **53 GB** (27 shards + 76 MB `meta.sidx`) | **1.70× lossless** (-37 GB) |
| **`speech_library` (20,056 pairs)** | 20 GB (40,112 WAVs + 45 MB JSONL) | **9.5 GB** (5 shards + 16 MB `meta.sidx`) | **2.07× lossless** (-10.5 GB) |
| **Total File Count** | 212,294 loose files | **42 files** | **5,054× fewer files** |
| **Bit-Exact Lossless Verification** | Reference | 106,142 / 106,142 records BLAKE3 verified; `0.00e+00` diff; SHA-256 WAV unpack verified | **100% Bit-Exact** |
| **Mixed Train+Val Loader Init** | > 6,000 ms (JSONL parse) | **39.9 ms** (`provenance` SHA: **3.31 s → 10.5 ms**) | **>150× – 315× faster** |
| **Training Throughput (PyTorch, B=16)** | 1,182.5 pairs/s (`w=0`) / 69.0 (`w=4` spawn) | **4,935 – 5,082 pairs/s** (Rust CLI: **6,754 pairs/s / 4.77 GB/s cold**) | **4.3× vs `w=0` / 73× vs `w=4`** |
| **Validation Throughput (`F_NOCACHE`)** | 890.6 pairs/s (`w=0`) / 70.9 (`w=4` spawn) | **3,102 – 3,496 pairs/s (2.19–2.47 GB/s)** | **3.9× vs `w=0` / 49× vs `w=4`** |

## CLI Commands

```bash
# Pack a SoundEx processed directory losslessly (uses all CPU cores)
cargo run --release -p solidset-cli -- pack-soundex \
  ../soundex/data/processed/music_library/processed/music_library-7fda9e58ab583617 \
  -o ./music_solid --profile balanced

# Verify 100% bit-exact BLAKE3 lossless integrity across all records & streams
cargo run --release -p solidset-cli -- verify ./music_solid

# Restore byte-for-byte SHA-256 identical WAVs + manifest.jsonl + recipe/summary
cargo run --release -p solidset-cli -- unpack-soundex ./music_solid -o ./music_restored

# Pack & restore lossless GOP-indexed MP4 video datasets
cargo run --release -p solidset-cli -- pack-video ./videos -o ./videos_solid
cargo run --release -p solidset-cli -- unpack-video ./videos_solid -o ./videos_restored

# Inspect metadata / ratios and benchmark training & validation throughput
cargo run --release -p solidset-cli -- inspect ./music_solid
cargo run --release -p solidset-cli -- bench ./music_solid --batch-size 16 --batches 100
```

## Python / PyTorch Drop-In API

```python
from solidset import (
    SolidSoundExDataset,
    SolidSoundExDataLoader,
    set_solid_dataset_epoch,
    pack_soundex,
    unpack_soundex,
)

train_ds = SolidSoundExDataset("./music_solid", split="train", segment_length=88200, augment=True, seed=42)
val_ds   = SolidSoundExDataset("./music_solid", split="validation", segment_length=88200, augment=False)

# Supports SolidSoundExDataset, Subset, and multi-corpus ConcatDataset + WeightedRandomSampler!
train_loader = SolidSoundExDataLoader(train_ds, batch_size=16, shuffle=True, drop_last=True, prefetch_depth=4)
val_loader   = SolidSoundExDataLoader(val_ds, batch_size=16, shuffle=False, prefetch_depth=4)
```

## Rust API

```rust
use solidset::{AccessHint, AudioPairRequest, IoConfig, SolidDataset, Split, unpack_soundex_processed};

let ds = SolidDataset::open_with_config("./music_solid", IoConfig::default(), false)?;
let train_ids = ds.split_indices(Split::Train);
let batch = ds.read_audio_pair_batch_f32(&[
    AudioPairRequest { record_idx: train_ids[0], crop_start: 12000, segment_length: 88200, gain: 1.0 },
], AccessHint::Training)?;

// Restore byte-identical WAVs + manifest.jsonl at any time:
unpack_soundex_processed("./music_solid", "./music_restored", true, |_, _| {})?;
```

## Workspace Crates
- `crates/solidset-format` — `.sset` shard & zero-copy `mmap` `.sidx` columnar index specification
- `crates/solidset-codec` — 100% bit-exact lossless audio (NEON/AVX2 SIMD, LPC8, Shift-Split, Partitioned Rice, Joint Paired) & video (MP4 GOP demux/remux, Raw GOP) codecs
- `crates/solidset-io` — macOS APFS (`pread`/`mmap`/`F_RDADVISE`/`F_NOCACHE`/`F_PREALLOCATE`/`clonefile`) & Linux (`io_uring`/`O_DIRECT`/`fallocate`/`fadvise`/`FICLONE`) storage engines
- `crates/solidset-pipeline` — Zero-allocation decode, async lookahead prefetcher, sharded compressed-block cache, and samplers
- `crates/solidset` — High-level public Rust API, SoundEx/MP4 packers, and SHA-256-verified unpackers
- `crates/solidset-cli` — Command-line pack, unpack, inspect, verify, and benchmark runner
- `crates/solidset-py` + `python/solidset` — PyO3 native extension & seamless PyTorch drop-in wrappers

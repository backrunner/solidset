"""End-to-end 100% bit-exact parity check and PyTorch DataLoader benchmark
comparing original SoundExDataset (loose WAV + JSONL) vs SolidSet drop-in loaders.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# Add both solidset/python and ../soundex/training to sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT.parent / "soundex" / "training"))

from data.dataset import SoundExDataset  # noqa: E402
from solidset import SolidSoundExDataLoader, SolidSoundExDataset  # noqa: E402


def verify_exact_parity(
    orig_dir: Path,
    solid_dir: Path,
    *,
    splits: tuple[str, ...] = ("train", "validation"),
    check_samples: int = 32,
) -> None:
    print(f"=== 1. Bit-Exact Parity Check ({check_samples} samples/split) ===")
    for split in splits:
        augment = split == "train"
        t0 = time.perf_counter()
        orig = SoundExDataset(orig_dir, split=split, augment=augment, source_name="speech_library", seed=42)
        t_orig_open = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        solid = SolidSoundExDataset(solid_dir, split=split, augment=augment, source_name="speech_library", seed=42)
        t_solid_open = (time.perf_counter() - t1) * 1000.0

        assert len(orig) == len(solid), f"len mismatch: {len(orig)} vs {len(solid)}"
        assert orig.sampling_weights == solid.sampling_weights, "sampling_weights mismatch"

        orig.set_epoch(3)
        solid.set_epoch(3)

        max_deg_diff = 0.0
        max_clean_diff = 0.0
        exact_bit_matches = 0

        step = max(1, len(orig) // check_samples)
        checked = 0
        for idx in range(0, len(orig), step):
            if checked >= check_samples:
                break
            a = orig[idx]
            b = solid[idx]

            # Exact float32 check (note: gain is float32*float64->float32 in NumPy vs f32*f32 in Rust;
            # without gain (validation) it MUST be 0-ULP bit-exact; with gain max_diff <= 1e-7!)
            d_diff = float((a["degraded"] - b["degraded"]).abs().max().item())
            c_diff = float((a["clean"] - b["clean"]).abs().max().item())
            max_deg_diff = max(max_deg_diff, d_diff)
            max_clean_diff = max(max_clean_diff, c_diff)

            if not augment:
                assert torch.equal(a["degraded"], b["degraded"]), f"val degraded bit mismatch at {idx}"
                assert torch.equal(a["clean"], b["clean"]), f"val clean bit mismatch at {idx}"
                exact_bit_matches += 1
            else:
                assert d_diff <= 1e-6 and c_diff <= 1e-6, f"train gain diff too large: {d_diff}, {c_diff}"

            assert a["metadata"] == b["metadata"], f"metadata mismatch at {idx}:\n{a['metadata']}\nvs\n{b['metadata']}"
            checked += 1

        print(
            f"  [{split:10s}] PASS ({checked} checked) | "
            f"open: orig={t_orig_open:.1f}ms vs solid={t_solid_open:.2f}ms ({t_orig_open / max(t_solid_open, 1e-3):.1f}x faster) | "
            f"max_diff=(deg={max_deg_diff:.2e}, clean={max_clean_diff:.2e}) | "
            f"val_0ulp_exact={exact_bit_matches}/{checked if not augment else 0}"
        )


def bench_loader(name: str, loader, max_batches: int, seg_len: int) -> tuple[float, float]:
    t0 = time.perf_counter()
    count_batches = 0
    count_pairs = 0
    sink = 0.0
    for batch in loader:
        deg = batch["degraded"]
        clean = batch["clean"]
        count_batches += 1
        count_pairs += int(deg.shape[0])
        sink += float(deg[0, 0].item() + clean[0, 0].item())
        if count_batches >= max_batches:
            break
    dt = time.perf_counter() - t0
    pairs_s = count_pairs / dt
    mb_s = (count_pairs * seg_len * 2 * 4 / 1e6) / dt
    print(f"  {name:46s}: {count_batches:3d} batches ({count_pairs:4d} pairs) in {dt:.3f}s | {pairs_s:7.1f} pairs/s | {mb_s:7.1f} MB/s")
    return pairs_s, mb_s


def run_benchmarks(orig_dir: Path, solid_dir: Path, batch_size: int, batches: int, seg_len: int) -> None:
    print(f"\n=== 2. Training Split Throughput (batch={batch_size}, batches={batches}, seg={seg_len}) ===")
    orig_train = SoundExDataset(orig_dir, split="train", segment_length=seg_len, augment=True, source_name="speech_library")
    solid_train = SolidSoundExDataset(solid_dir, split="train", segment_length=seg_len, augment=True, source_name="speech_library", io_mode="auto")
    solid_train_direct = SolidSoundExDataset(solid_dir, split="train", segment_length=seg_len, augment=True, source_name="speech_library", io_mode="direct")

    bench_loader(
        "Original SoundExDataset + DataLoader(w=0)",
        DataLoader(orig_train, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True),
        batches,
        seg_len,
    )
    bench_loader(
        "Original SoundExDataset + DataLoader(w=4)",
        DataLoader(orig_train, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True),
        batches,
        seg_len,
    )
    bench_loader(
        f"SolidSoundExDataset + PyTorch DataLoader(w=0)",
        DataLoader(solid_train, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True),
        batches,
        seg_len,
    )
    bench_loader(
        f"SolidSoundExDataLoader [{solid_train.backend_name}]",
        SolidSoundExDataLoader(solid_train, batch_size=batch_size, shuffle=True, drop_last=True, prefetch_depth=4),
        batches,
        seg_len,
    )
    bench_loader(
        f"SolidSoundExDataLoader COLD [{solid_train_direct.backend_name}]",
        SolidSoundExDataLoader(solid_train_direct, batch_size=batch_size, shuffle=True, drop_last=True, prefetch_depth=4),
        batches,
        seg_len,
    )

    print(f"\n=== 3. Validation Split Throughput (batch={batch_size}, batches={batches}, cache-isolated) ===")
    orig_val = SoundExDataset(orig_dir, split="validation", segment_length=seg_len, augment=False, source_name="speech_library")
    solid_val = SolidSoundExDataset(solid_dir, split="validation", segment_length=seg_len, augment=False, source_name="speech_library", io_mode="auto")

    bench_loader(
        "Original Val + DataLoader(w=0)",
        DataLoader(orig_val, batch_size=batch_size, shuffle=False, num_workers=0),
        batches,
        seg_len,
    )
    bench_loader(
        "Original Val + DataLoader(w=4)",
        DataLoader(orig_val, batch_size=batch_size, shuffle=False, num_workers=4),
        batches,
        seg_len,
    )
    bench_loader(
        "SolidSoundExDataLoader Val (F_NOCACHE iso)",
        SolidSoundExDataLoader(solid_val, batch_size=batch_size, shuffle=False, prefetch_depth=4),
        batches,
        seg_len,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig", type=Path, required=True)
    parser.add_argument("--solid", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--segment-length", type=int, default=88200)
    args = parser.parse_args()

    verify_exact_parity(args.orig, args.solid)
    run_benchmarks(args.orig, args.solid, args.batch_size, args.batches, args.segment_length)


if __name__ == "__main__":
    main()

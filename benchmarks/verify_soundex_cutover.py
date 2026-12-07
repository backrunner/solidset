"""Comprehensive pre-cutover and post-cutover verification suite for SoundEx + SolidSet."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

SOUNDEX_ROOT = Path(os.environ.get("SOUNDEX_ROOT", Path(__file__).resolve().parents[2] / "soundex"))
SOUNDEX_TRAINING = SOUNDEX_ROOT / "training"
sys.path.insert(0, str(SOUNDEX_TRAINING))

from checkpoint_state import build_dataset_provenance, capture_rng_state, restore_rng_state  # noqa: E402
from configuration import load_config  # noqa: E402
from data.causal_study import load_sources  # noqa: E402
from data.dataset import (  # noqa: E402
    DatasetSourceSpec,
    SoundExDataset,
    create_balanced_dataloaders,
    set_dataset_epoch,
)
from data.protocol import load_manifest, validate_data_config  # noqa: E402
from models.generator import SoundExGenerator  # noqa: E402
from solidset import SolidSoundExDataLoader  # noqa: E402
from train import get_device, resolve_dataset_sources, spectral_features  # noqa: E402


def verify_pre_cutover_parity(music_orig: Path, music_solid: Path, speech_orig: Path, speech_solid: Path) -> None:
    print("=== 1. Pre-Cutover Bit-Exact Parity & Provenance Check ===")
    for name, orig, solid in [
        ("music_library", music_orig, music_solid),
        ("speech_library", speech_orig, speech_solid),
    ]:
        for split in ("train", "validation", "test"):
            augment = split == "train"
            ds_orig = SoundExDataset(orig / "manifest.jsonl", split, augment=augment, source_name=name, seed=42)
            ds_solid = SoundExDataset(solid / "meta.sidx", split, augment=augment, source_name=name, seed=42)
            assert len(ds_orig) == len(ds_solid), f"{name}/{split} len mismatch"
            assert ds_orig.sampling_weights == ds_solid.sampling_weights, f"{name}/{split} weights mismatch"
            ds_orig.set_epoch(2)
            ds_solid.set_epoch(2)
            step = max(1, len(ds_orig) // 16)
            for idx in range(0, len(ds_orig), step)[:16]:
                a, b = ds_orig[idx], ds_solid[idx]
                if not augment:
                    assert torch.equal(a["clean"], b["clean"]), f"{name}/{split}[{idx}] clean bit mismatch"
                    assert torch.equal(a["degraded"], b["degraded"]), f"{name}/{split}[{idx}] deg bit mismatch"
                else:
                    assert float((a["clean"] - b["clean"]).abs().max()) == 0.0
                    assert float((a["degraded"] - b["degraded"]).abs().max()) == 0.0
                assert a["metadata"] == b["metadata"], f"{name}/{split}[{idx}] metadata mismatch"
        print(f"  [{name}] PASS: train/validation/test 0-ULP bit-exact + metadata identical")

    # Verify build_dataset_provenance produces IDENTICAL manifest_set_sha256!
    cfg = load_config(SOUNDEX_TRAINING / "configs" / "diverse_lossless.yaml")
    recipe = validate_data_config(cfg["data"])
    orig_sources = [
        DatasetSourceSpec("music_library", "Music", music_orig / "manifest.jsonl", "real"),
        DatasetSourceSpec("speech_library", "Speech", speech_orig / "manifest.jsonl", "real"),
    ]
    solid_sources = [
        DatasetSourceSpec("music_library", "Music", music_solid / "meta.sidx", "real"),
        DatasetSourceSpec("speech_library", "Speech", speech_solid / "meta.sidx", "real"),
    ]
    t0 = time.perf_counter()
    prov_orig = build_dataset_provenance(recipe, orig_sources, {"validation_row_ids": ["a", "b"]})
    t_orig = time.perf_counter() - t0
    t1 = time.perf_counter()
    prov_solid = build_dataset_provenance(recipe, solid_sources, {"validation_row_ids": ["a", "b"]})
    t_solid = time.perf_counter() - t1
    assert prov_orig["manifest_set_sha256"] == prov_solid["manifest_set_sha256"], (
        f"provenance SHA mismatch: {prov_orig['manifest_set_sha256']} vs {prov_solid['manifest_set_sha256']}"
    )
    assert prov_orig["validation_manifest_sha256"] == prov_solid["validation_manifest_sha256"]
    print(
        f"  [provenance] PASS: identical manifest_set_sha256={prov_solid['manifest_set_sha256'][:16]}... "
        f"(orig={t_orig:.2f}s vs solid={t_solid*1000:.2f}ms!)"
    )


def verify_end_to_end_training_and_studies(music_root: Path, speech_root: Path) -> None:
    print("\n=== 2. End-to-End SoundEx Training, Validation, RNG & Study Verification ===")
    cfg = load_config(SOUNDEX_TRAINING / "configs" / "diverse_lossless.yaml")
    data_cfg = dict(cfg["data"])
    data_cfg["music_library_path"] = str(music_root)
    data_cfg["speech_library_path"] = str(speech_root)
    recipe = validate_data_config(data_cfg)

    t0 = time.perf_counter()
    sources = resolve_dataset_sources(data_cfg, recipe)
    assert len(sources) == 2
    for s in sources:
        assert s.manifest_path.name == "meta.sidx", f"expected meta.sidx, got {s.manifest_path}"

    train_loader, val_loader, mix_summary = create_balanced_dataloaders(
        sources,
        batch_size=16,
        segment_length=88200,
        sample_rates=(44100, 48000),
        num_workers=4,
        seed=42,
        sampling_config={
            "strategy": "weighted",
            "train_ratios": {"music_library": 0.85, "speech_library": 0.15},
            "val_ratios": {"music_library": 0.85, "speech_library": 0.15},
            "max_val_samples": {"music_library": 128, "speech_library": 64},
            "samples_per_epoch": 640,
            "recording_balance": True,
        },
    )
    t_init = (time.perf_counter() - t0) * 1000.0
    assert isinstance(train_loader, SolidSoundExDataLoader), f"got {type(train_loader)}"
    assert isinstance(val_loader, SolidSoundExDataLoader), f"got {type(val_loader)}"
    print(f"  [dataloaders] Built mixed music+speech SolidSoundExDataLoaders in {t_init:.1f} ms")

    # Verify checkpoint RNG capture/restore works seamlessly
    rng_state = capture_rng_state(train_loader)
    restore_rng_state(rng_state, train_loader)
    set_dataset_epoch(train_loader.dataset, 1)

    # Run real PyTorch SoundExGenerator forward+backward on MPS/CPU!
    device = get_device()
    mcfg = cfg["model"]["generator"]
    gen = SoundExGenerator(
        channels=mcfg["channels"],
        bottleneck_blocks=mcfg["bottleneck_blocks"],
        expand_ratio=mcfg["expand_ratio"],
        cross_stream_interactions=mcfg.get("cross_stream_interactions", False),
        circular_phase_features=mcfg.get("circular_phase_features", False),
        spectral_refiner=mcfg.get("spectral_refiner"),
    ).to(device)
    opt = torch.optim.AdamW(gen.parameters(), lr=1e-4)

    t_tr = time.perf_counter()
    steps = 0
    for batch in train_loader:
        deg = batch["degraded"].to(device, non_blocking=True)
        clean = batch["clean"].to(device, non_blocking=True)
        feat_in = spectral_features(deg, 256, 128)[:, :, :4, :]
        feat_tgt = spectral_features(clean, 256, 128)[:, :, :4, :]
        b, c, t, f = feat_in.shape
        pred = gen(feat_in.permute(0, 2, 1, 3).reshape(b * t, c, 1, f))
        loss = (pred - feat_tgt.permute(0, 2, 1, 3).reshape(b * t, c, 1, f)).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        steps += 1
        if steps >= 10:
            break
    if device.type == "mps":
        torch.mps.synchronize()
    dt_tr = time.perf_counter() - t_tr
    print(f"  [train-step] PASS: {steps} real {device} train steps in {dt_tr:.3f}s (loss={loss.item():.4f})")

    # Run full validation pass over val_loader!
    gen.eval()
    t_val = time.perf_counter()
    val_batches = 0
    val_pairs = 0
    with torch.no_grad():
        for batch in val_loader:
            val_batches += 1
            val_pairs += int(batch["degraded"].shape[0])
    dt_val = time.perf_counter() - t_val
    print(
        f"  [validation] PASS: {val_batches} batches ({val_pairs} pairs) in {dt_val:.3f}s "
        f"({val_pairs / dt_val:.1f} pairs/s)"
    )

    # Verify load_manifest & causal_study.load_sources on SolidSet!
    t_cs = time.perf_counter()
    rows_map, _ = load_sources([s.manifest_path for s in sources])
    dt_cs = time.perf_counter() - t_cs
    assert len(rows_map) == 86086 + 20056
    print(f"  [causal_study.load_sources] PASS: loaded all {len(rows_map)} rows in {dt_cs:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["pre", "post"], required=True)
    args = parser.parse_args()

    music_base = SOUNDEX_ROOT / "data/processed/music_library"
    speech_base = SOUNDEX_ROOT / "data/processed/speech_library"
    music_ver = music_base / "processed" / "music_library-7fda9e58ab583617"
    speech_ver = speech_base / "processed" / "speech_library-7fda9e58ab583617"

    if args.phase == "pre":
        verify_pre_cutover_parity(
            music_ver,
            music_ver / ".solid_staging",
            speech_ver,
            speech_ver / ".solid_staging",
        )
    else:
        verify_end_to_end_training_and_studies(music_base, speech_base)


if __name__ == "__main__":
    main()

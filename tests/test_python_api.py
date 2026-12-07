"""Self-contained unit tests for the SolidSet Python API, lossless unpack, and PyTorch drop-in loaders."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Subset, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parent.parent
try:
    import solidset
except ImportError:
    sys.path.insert(0, str(REPO_ROOT / "python"))
    import solidset


def _write_f32_wav(path: Path, samples: np.ndarray, sample_rate: int = 44100) -> None:
    arr = np.ascontiguousarray(samples, dtype="<f4")
    raw = arr.tobytes()
    data_len = len(raw)
    riff_len = 4 + 24 + 8 + data_len
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_len,
        b"WAVE",
        b"fmt ",
        16,
        3,
        1,
        sample_rate,
        sample_rate * 4,
        4,
        32,
        b"data",
        data_len,
    )
    path.write_bytes(hdr + raw)


def test_host_ram_and_cow_clone(tmp_path: Path) -> None:
    assert solidset.host_ram_bytes() > 0
    src = tmp_path / "src.bin"
    dst = tmp_path / "dst.bin"
    payload = b"solidset-cow-test" * 1024
    src.write_bytes(payload)
    solidset.clone_file_cow(str(src), str(dst))
    assert dst.read_bytes() == payload


def test_lossless_mp4_video_roundtrip_and_unpack(tmp_path: Path) -> None:
    vid_in = tmp_path / "mp4s"
    vid_in.mkdir()
    mp4_path = vid_in / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=25:duration=2",
            "-c:v",
            "libx264",
            "-g",
            "25",
            "-keyint_min",
            "25",
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ],
        check=True,
    )
    out_dir = tmp_path / "solid_vid"
    stats = solidset.pack_video(str(vid_in), str(out_dir), split="train")
    assert stats["records_written"] == 1

    ds = solidset.SolidDataset.open(str(out_dir), verify_index=True)
    assert ds.verify_lossless() == (1, 1)

    vds = solidset.SolidVideoDataset(str(out_dir), split="train", clip_frames=10)
    clip = vds.read_clip(0, start_frame=30, frame_count=10)
    assert clip["kind"] == "bitstream"
    assert clip["codec_fourcc"] == "avc1"
    assert clip["first_frame_idx"] == 25
    assert len(clip["packets"]) == 25
    assert clip["packets"][0]["is_keyframe"] is True

    # Restore back into playable MP4 and verify via ffprobe!
    unpacked_dir = tmp_path / "unpacked_vid"
    ustats = solidset.unpack_video(str(out_dir), str(unpacked_dir))
    assert ustats["files_written"] == 1
    restored = unpacked_dir / "clip.mp4"
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,nb_read_frames",
            "-of",
            "default=noprint_wrappers=1",
            str(restored),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "codec_name=h264" in probe.stdout
    assert "width=160" in probe.stdout
    assert "height=120" in probe.stdout
    assert "nb_read_frames=50" in probe.stdout


def test_soundex_pack_unpack_sha256_and_concat_loader(tmp_path: Path) -> None:
    src_dir = tmp_path / "soundex_src"
    (src_dir / "audio" / "train").mkdir(parents=True)
    (src_dir / "audio" / "validation").mkdir(parents=True)

    n = 110_000
    t = np.arange(n, dtype=np.float32)
    clean_base = (np.rint(np.sin(t * 0.04) * 20000.0).astype(np.int16).astype(np.float32)) / 32768.0
    deg_base = (np.sin(t * 0.04) * 0.61 + np.cos(t * 0.13) * 0.02).astype(np.float32)

    rows = []
    for i in range(12):
        split = "train" if i < 8 else "validation"
        rid = f"row_{i:04d}"
        c_rel = f"audio/{split}/{rid}_clean.wav"
        d_rel = f"audio/{split}/{rid}_degraded.wav"
        _write_f32_wav(src_dir / c_rel, clean_base)
        _write_f32_wav(src_dir / d_rel, deg_base)
        c_sha = hashlib.sha256((src_dir / c_rel).read_bytes()).hexdigest()
        d_sha = hashlib.sha256((src_dir / d_rel).read_bytes()).hexdigest()
        rows.append(
            {
                "row_id": rid,
                "split": split,
                "corpus": "synthetic_test",
                "corpus_version": "v1",
                "track_id": f"track_{i % 2}",
                "source_id": f"track_{i % 2}",
                "split_group": f"g_{i % 2}",
                "codec_id": "mp3-cbr-128",
                "codec": "mp3",
                "encoder": "libmp3lame",
                "codec_mode": "cbr",
                "codec_setting": 128.0,
                "codec_weight": 0.5,
                "channel_role": "left",
                "channel_weight": 0.25,
                "sampling_weight": 0.125,
                "sample_rate": 44100,
                "source_channels": 2,
                "start_sample": 0,
                "length_samples": n,
                "alignment_offset_samples": 0,
                "residual_alignment_samples": 0,
                "measured_cutoff_hz": 16000.0,
                "held_out": False,
                "clean_path": c_rel,
                "degraded_path": d_rel,
                "clean_checksum": c_sha,
                "degraded_checksum": d_sha,
                "source_metadata": {"genre": "ambient", "artist": "tester"},
            }
        )
    (src_dir / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (src_dir / "recipe.json").write_text('{"recipe_version": "test"}\n')
    (src_dir / "summary.json").write_text('{"rows": 12}\n')

    out_dir = tmp_path / "solid_out"
    stats = solidset.pack_soundex(str(src_dir), str(out_dir), profile="balanced")
    assert stats["records_written"] == 12
    assert stats["deduplicated_streams"] == 11

    raw_ds = solidset.SolidDataset.open(str(out_dir), verify_index=True)
    assert raw_ds.verify_lossless() == (12, 12)
    assert solidset.is_solidset_path(out_dir)

    prov = solidset.load_solidset_provenance(out_dir)
    assert prov["sha256"] == hashlib.sha256((src_dir / "manifest.jsonl").read_bytes()).hexdigest()

    # Byte-for-byte SHA-256 identical unpack!
    restored_dir = tmp_path / "restored_soundex"
    ustats = solidset.unpack_soundex(str(out_dir), str(restored_dir), verify_sha256=True)
    assert ustats["records_unpacked"] == 12
    assert ustats["sha256_verified_files"] == 24
    assert (restored_dir / "manifest.jsonl").is_file()
    assert (restored_dir / "recipe.json").is_file()
    for r in rows:
        assert (restored_dir / r["clean_path"]).read_bytes() == (src_dir / r["clean_path"]).read_bytes()
        assert (restored_dir / r["degraded_path"]).read_bytes() == (src_dir / r["degraded_path"]).read_bytes()

    # Validation split: 0-ULP bit-exact match
    val_ds = solidset.SolidSoundExDataset(
        out_dir, split="validation", segment_length=88200, augment=False, source_name="test"
    )
    assert len(val_ds) == 4
    s0 = val_ds[0]
    start = (n - 88200) // 2
    assert torch.equal(s0["clean"], torch.from_numpy(clean_base[start : start + 88200]))
    assert torch.equal(s0["degraded"], torch.from_numpy(deg_base[start : start + 88200]))
    assert s0["metadata"]["genre"] == "ambient"
    assert s0["metadata"]["crop_start_sample"] == start

    # Multi-corpus ConcatDataset([Subset(a), b]) + WeightedRandomSampler!
    tr_a = solidset.SolidSoundExDataset(
        out_dir, split="train", segment_length=88200, augment=True, source_name="corpus_a", seed=42
    )
    tr_b = solidset.SolidSoundExDataset(
        out_dir, split="train", segment_length=88200, augment=True, source_name="corpus_b", seed=99
    )
    concat = ConcatDataset([Subset(tr_a, [0, 1, 2, 3]), tr_b])
    solidset.set_solid_dataset_epoch(concat, 5)
    assert tr_a.epoch == 5 and tr_b.epoch == 5
    sampler = WeightedRandomSampler(torch.ones(len(concat), dtype=torch.double), num_samples=8, replacement=True)
    loader = solidset.SolidSoundExDataLoader(concat, batch_size=4, sampler=sampler, drop_last=True)
    batches = list(loader)
    assert len(batches) == 2
    assert batches[0]["degraded"].shape == (4, 88200)
    assert batches[0]["clean"].shape == (4, 88200)
    assert set(batches[0]["metadata"]["source_name"]).issubset({"corpus_a", "corpus_b"})

"""Seamless drop-in replacement for `soundex/training/data/dataset.py` backed by SolidSet.

Guarantees 100% bit-exact parity with `SoundExDataset`:
- Identical SHA-256 + NumPy PCG64 deterministic crop_start and gain augmentation per (seed, epoch, idx).
- Identical returned sample structure: `{"degraded": Tensor, "clean": Tensor, "metadata": {...}}`.
- Works with standard PyTorch `DataLoader` AND the GIL-free Rust async `SolidSoundExDataLoader`
  (supporting `SolidSoundExDataset`, `Subset`, AND multi-corpus `ConcatDataset`!).
"""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, Subset

from solidset._solidset import (
    SolidDataset as _RustSolidDataset,
    start_multi_audio_pair_prefetcher as _start_multi_prefetcher,
)

SOLID_INDEX_NAME = "meta.sidx"


def is_solidset_path(path: str | Path) -> bool:
    """Return True if `path` is a `meta.sidx` file or a directory containing `meta.sidx`."""
    p = Path(path)
    if p.is_file():
        return p.name == SOLID_INDEX_NAME
    return p.is_dir() and (p / SOLID_INDEX_NAME).is_file()


def load_solidset_provenance(path: str | Path) -> dict[str, Any]:
    """Return instant (<1 ms) checkpoint provenance metadata matching SoundEx's manifest binding.

    Returns `{"sha256": <original_manifest_sha256 or index_sha256>, "summary": <summary dict>}`.
    """
    p = Path(path)
    idx_path = p if p.is_file() else p / SOLID_INDEX_NAME
    rust = _RustSolidDataset.open(str(idx_path))
    meta_raw = rust.read_dataset_meta_json()
    meta = json.loads(meta_raw) if meta_raw else {}

    sha = meta.get("original_manifest_sha256")
    if not sha:
        h = hashlib.sha256()
        with idx_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()

    summary = meta.get("summary")
    if not isinstance(summary, dict):
        s = rust.summary()
        summary = {
            "rows": s["records"],
            "rows_by_split": {
                "train": s["train_records"],
                "validation": s["validation_records"],
                "test": s["test_records"],
            },
        }
    return {"sha256": str(sha), "summary": summary, "dataset_meta": meta}


def _recording_weights_from_tracks(
    track_ids: Sequence[str], base_weights: Sequence[float]
) -> list[float]:
    counts = Counter(track_ids)
    return [
        float(w) / max(counts[tid], 1)
        for tid, w in zip(track_ids, base_weights, strict=True)
    ]


class _LazyRowView:
    """Lightweight read-only dict-like view over a single SolidSet columnar row."""

    __slots__ = ("_ds", "_record_idx", "_split")

    def __init__(self, ds: _RustSolidDataset, record_idx: int, split: str) -> None:
        self._ds = ds
        self._record_idx = record_idx
        self._split = split

    def __getitem__(self, key: str) -> Any:
        if key == "split":
            return self._split
        if key in (
            "schema_version",
            "sample_rate",
            "length_samples",
            "start_sample",
            "source_channels",
            "alignment_offset_samples",
            "residual_alignment_samples",
        ):
            return self._ds.column_i64(key, self._record_idx)
        if key in (
            "codec_setting",
            "codec_weight",
            "channel_weight",
            "sampling_weight",
            "measured_cutoff_hz",
        ):
            return self._ds.column_f64(key, self._record_idx)
        if key == "held_out":
            return self._ds.column_bool(key, self._record_idx)
        if key == "source_metadata":
            raw = self._ds.read_entity_metadata_json(self._record_idx)
            return json.loads(raw) if raw else {}
        val = self._ds.column_str(key, self._record_idx)
        if val is None:
            raise KeyError(key)
        return val

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


class _LazyRowsList(Sequence[_LazyRowView]):
    __slots__ = ("_ds", "_indices", "_split")

    def __init__(self, ds: _RustSolidDataset, indices: list[int], split: str) -> None:
        self._ds = ds
        self._indices = indices
        self._split = split

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> _LazyRowView:  # type: ignore[override]
        return _LazyRowView(self._ds, self._indices[index], self._split)


class SolidSoundExDataset(Dataset):
    """Drop-in replacement for `SoundExDataset` reading from a SolidSet (`.sset` + `meta.sidx`)."""

    def __init__(
        self,
        dataset_path: str | Path,
        split: str,
        segment_length: int = 88200,
        sample_rates: Sequence[int] = (44100, 48000),
        augment: bool = True,
        source_name: str = "unknown",
        seed: int = 42,
        audit: bool = False,
        balance_recordings: bool = False,
        io_mode: str = "auto",
        isolate_validation_cache: bool = True,
    ) -> None:
        path = Path(dataset_path)
        self.root = path.parent if path.is_file() else path
        self.manifest_path = (path if path.is_file() else path / SOLID_INDEX_NAME).resolve()
        self._rust = _RustSolidDataset.open(
            str(self.manifest_path),
            io_mode=io_mode,
            isolate_validation_cache=isolate_validation_cache,
            verify_index=audit,
        )
        self.split = split
        self.segment_length = int(segment_length)
        self.sample_rates = frozenset(int(rate) for rate in sample_rates)
        self.augment = bool(augment)
        self.source_name = str(source_name)
        self.seed = int(seed)
        self.epoch = 0
        self.balance_recordings = bool(balance_recordings)
        self._is_validation = split in ("validation", "val", "test")

        self.record_indices: list[int] = self._rust.split_indices(split)
        if not self.record_indices:
            raise ValueError(f"No SolidSet rows for split={split} in {dataset_path}")

        self._lengths: list[int] = self._rust.column_many_i64("length_samples", self.record_indices)
        self._sample_rates: list[int] = self._rust.column_many_i64("sample_rate", self.record_indices)

        for sr in set(self._sample_rates):
            if sr not in self.sample_rates:
                raise ValueError(
                    f"SolidSet contains sample_rate={sr} not in {sorted(self.sample_rates)}"
                )

        base_weights = self._rust.sampling_weights(self.record_indices)
        if balance_recordings:
            track_ids = self._rust.column_many_str("track_id", self.record_indices)
            self.sampling_weights = _recording_weights_from_tracks(track_ids, base_weights)
        else:
            self.sampling_weights = base_weights

        self.rows = _LazyRowsList(self._rust, self.record_indices, split)

    @property
    def backend_name(self) -> str:
        return self._rust.backend_name

    def __len__(self) -> int:
        return len(self.record_indices)

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("dataset epoch must be non-negative")
        self.epoch = int(epoch)

    def _generator(self, idx: int, stream: str) -> np.random.Generator:
        material = f"{self.seed}:{self.epoch}:{idx}:{stream}".encode()
        seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
        return np.random.default_rng(seed)

    def compute_crop_and_gain(self, idx: int) -> tuple[int, int, float]:
        """Exact deterministic crop_start & gain matching original `SoundExDataset` bit-for-bit."""
        rec_idx = self.record_indices[idx]
        expected_length = self._lengths[idx]
        start = 0
        if expected_length > self.segment_length:
            if self.augment:
                generator = self._generator(idx, "crop")
                start = int(generator.integers(0, expected_length - self.segment_length + 1))
            else:
                start = (expected_length - self.segment_length) // 2

        gain = 1.0
        if self.augment:
            generator = self._generator(idx, "gain")
            gain_db = float(generator.uniform(-6.0, 3.0))
            gain = float(10.0 ** (gain_db / 20.0))
        return rec_idx, start, gain

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec_idx, start, gain = self.compute_crop_and_gain(idx)
        deg_np, clean_np = self._rust.read_audio_pair_f32(
            rec_idx,
            start,
            self.segment_length,
            gain=gain,
            validation=self._is_validation,
        )
        metadata = self._rust.soundex_metadata(rec_idx, self.source_name, start)
        return {
            "degraded": torch.from_numpy(deg_np),
            "clean": torch.from_numpy(clean_np),
            "metadata": metadata,
        }


def set_solid_dataset_epoch(dataset: Dataset, epoch: int) -> None:
    """Propagate epoch into nested SolidSoundExDataset / Subset / ConcatDataset."""
    if isinstance(dataset, SolidSoundExDataset):
        dataset.set_epoch(epoch)
    elif isinstance(dataset, Subset):
        set_solid_dataset_epoch(dataset.dataset, epoch)
    elif isinstance(dataset, ConcatDataset):
        for child in dataset.datasets:
            set_solid_dataset_epoch(child, epoch)


def _flatten_solid_dataset(
    dataset: Dataset,
) -> tuple[list[SolidSoundExDataset], list[tuple[int, list[int] | None, int]]]:
    """Flatten arbitrarily nested SolidSoundExDataset / Subset / ConcatDataset into
    `(unique_leaf_datasets, segments)` where each segment is `(leaf_idx, subset_indices, cum_end)`.
    """
    leaves: list[SolidSoundExDataset] = []
    leaf_id_map: dict[int, int] = {}
    segments: list[tuple[int, list[int] | None, int]] = []
    total = 0

    def walk(node: Dataset, index_chain: list[int] | None) -> None:
        nonlocal total
        if isinstance(node, SolidSoundExDataset):
            key = id(node)
            if key not in leaf_id_map:
                leaf_id_map[key] = len(leaves)
                leaves.append(node)
            leaf_idx = leaf_id_map[key]
            count = len(index_chain) if index_chain is not None else len(node)
            total += count
            segments.append((leaf_idx, index_chain, total))
        elif isinstance(node, Subset):
            sub_idxs = [int(i) for i in node.indices]
            if index_chain is not None:
                mapped = [sub_idxs[i] for i in index_chain]
            else:
                mapped = sub_idxs
            walk(node.dataset, mapped)
        elif isinstance(node, ConcatDataset):
            if index_chain is None:
                for child in node.datasets:
                    walk(child, None)
            else:
                cum = node.cumulative_sizes
                for global_i in index_chain:
                    part_i = bisect_right(cum, global_i)
                    local_i = global_i if part_i == 0 else global_i - cum[part_i - 1]
                    walk(node.datasets[part_i], [local_i])
        else:
            raise TypeError(f"SolidSoundExDataLoader only supports SolidSoundExDataset trees, got {type(node)}")

    walk(dataset, None)
    return leaves, segments


def _collate_metadata_dicts(metas: list[dict[str, Any]]) -> dict[str, Any]:
    if not metas:
        return {}
    out: dict[str, Any] = {}
    for k in metas[0]:
        vals = [m[k] for m in metas]
        first = vals[0]
        if isinstance(first, bool):
            out[k] = torch.tensor(vals, dtype=torch.bool)
        elif isinstance(first, int):
            out[k] = torch.tensor(vals, dtype=torch.long)
        elif isinstance(first, float):
            out[k] = torch.tensor(vals, dtype=torch.float64)
        else:
            out[k] = vals
    return out


class SolidSoundExDataLoader:
    """Single-process, GIL-free Rust async prefetch DataLoader drop-in for PyTorch training/val.

    Supports single `SolidSoundExDataset`, `Subset`, AND multi-corpus `ConcatDataset`
    (e.g., mixed `music_library` + `speech_library` with `WeightedRandomSampler`).
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        batch_size: int = 16,
        shuffle: bool = False,
        sampler: Any | None = None,
        drop_last: bool = False,
        pin_memory: bool = False,
        prefetch_depth: int = 4,
        seed: int = 42,
    ) -> None:
        self._leaves, self._segments = _flatten_solid_dataset(dataset)
        if not self._leaves:
            raise ValueError("SolidSoundExDataLoader received an empty dataset")
        seg_lens = {leaf.segment_length for leaf in self._leaves}
        if len(seg_lens) != 1:
            raise ValueError(f"All concatenated SolidSoundExDatasets must share segment_length, got {seg_lens}")
        self._segment_length = self._leaves[0].segment_length
        self._is_validation = all(leaf._is_validation for leaf in self._leaves)
        self._cum_ends = [seg[2] for seg in self._segments]

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.sampler = sampler
        self.drop_last = bool(drop_last)
        self.pin_memory = bool(pin_memory) and torch.cuda.is_available()
        self.prefetch_depth = int(prefetch_depth)
        self.seed = int(seed)
        self._iter_count = 0

    def __len__(self) -> int:
        n = len(self.sampler) if self.sampler is not None else len(self.dataset)  # type: ignore[arg-type]
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def _resolve_index(self, global_i: int) -> tuple[int, int]:
        seg_i = bisect_right(self._cum_ends, global_i)
        leaf_idx, subset_indices, _ = self._segments[seg_i]
        local_i = global_i if seg_i == 0 else global_i - self._cum_ends[seg_i - 1]
        ds_i = subset_indices[local_i] if subset_indices is not None else local_i
        return leaf_idx, ds_i

    def _epoch_indices(self) -> list[int]:
        if self.sampler is not None:
            return [int(i) for i in self.sampler]
        n = len(self.dataset)  # type: ignore[arg-type]
        if not self.shuffle:
            return list(range(n))
        epoch = self._leaves[0].epoch
        rng = np.random.default_rng(self.seed + epoch * 1009 + self._iter_count)
        return rng.permutation(n).tolist()

    def __iter__(self) -> Iterator[dict[str, Any]]:
        self._iter_count += 1
        indices = self._epoch_indices()
        if self.drop_last:
            usable = (len(indices) // self.batch_size) * self.batch_size
            indices = indices[:usable]

        pin = self.pin_memory

        # Single-corpus fast path (zero per-item metadata collation loop!)
        if len(self._leaves) == 1:
            leaf = self._leaves[0]
            batches_plan: list[tuple[list[int], list[int], list[float]]] = []
            for b_start in range(0, len(indices), self.batch_size):
                batch_idxs = indices[b_start : b_start + self.batch_size]
                rec_ids: list[int] = []
                starts: list[int] = []
                gains: list[float] = []
                for gi in batch_idxs:
                    _, ds_i = self._resolve_index(gi)
                    rec_idx, crop_start, gain = leaf.compute_crop_and_gain(ds_i)
                    rec_ids.append(rec_idx)
                    starts.append(crop_start)
                    gains.append(gain)
                batches_plan.append((rec_ids, starts, gains))

            prefetcher = leaf._rust.start_audio_pair_prefetcher(
                batches_plan,
                self._segment_length,
                validation=self._is_validation,
                prefetch_depth=self.prefetch_depth,
            )
            rust_ds = leaf._rust
            source_name = leaf.source_name
            for deg_np, clean_np, rec_indices, crop_starts in prefetcher:
                deg_t = torch.from_numpy(deg_np)
                clean_t = torch.from_numpy(clean_np)
                if pin:
                    deg_t = deg_t.pin_memory()
                    clean_t = clean_t.pin_memory()
                meta = rust_ds.soundex_metadata_batch(rec_indices, source_name, crop_starts)
                meta["codec_setting"] = torch.from_numpy(meta["codec_setting"])
                meta["sample_rate"] = torch.from_numpy(meta["sample_rate"])
                meta["cutoff_hz"] = torch.from_numpy(meta["cutoff_hz"])
                meta["crop_start_sample"] = torch.from_numpy(meta["crop_start_sample"])
                meta["held_out"] = torch.from_numpy(meta["held_out"])
                yield {
                    "degraded": deg_t,
                    "clean": clean_t,
                    "metadata": meta,
                }
            return

        # Multi-corpus ConcatDataset path (parallel Rust prefetcher across all corpora!)
        multi_plan: list[tuple[list[int], list[int], list[int], list[float]]] = []
        for b_start in range(0, len(indices), self.batch_size):
            batch_idxs = indices[b_start : b_start + self.batch_size]
            ds_ids: list[int] = []
            rec_ids = []
            starts = []
            gains = []
            for gi in batch_idxs:
                leaf_idx, ds_i = self._resolve_index(gi)
                rec_idx, crop_start, gain = self._leaves[leaf_idx].compute_crop_and_gain(ds_i)
                ds_ids.append(leaf_idx)
                rec_ids.append(rec_idx)
                starts.append(crop_start)
                gains.append(gain)
            multi_plan.append((ds_ids, rec_ids, starts, gains))

        rust_leaves = [leaf._rust for leaf in self._leaves]
        prefetcher = _start_multi_prefetcher(
            rust_leaves,
            multi_plan,
            self._segment_length,
            validation=self._is_validation,
            prefetch_depth=self.prefetch_depth,
        )
        for deg_np, clean_np, ds_indices, rec_indices, crop_starts in prefetcher:
            deg_t = torch.from_numpy(deg_np)
            clean_t = torch.from_numpy(clean_np)
            if pin:
                deg_t = deg_t.pin_memory()
                clean_t = clean_t.pin_memory()
            metas = [
                self._leaves[di]._rust.soundex_metadata(
                    int(r), self._leaves[di].source_name, int(cs)
                )
                for di, r, cs in zip(ds_indices, rec_indices, crop_starts, strict=True)
            ]
            yield {
                "degraded": deg_t,
                "clean": clean_t,
                "metadata": _collate_metadata_dicts(metas),
            }

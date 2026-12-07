"""PyTorch Dataset wrapper for 100% lossless GOP-indexed video datasets in SolidSet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from solidset._solidset import SolidDataset as _RustSolidDataset


class SolidVideoDataset(Dataset):
    """Random-access lossless video clip dataset backed by SolidSet GOP pushdown."""

    def __init__(
        self,
        dataset_path: str | Path,
        *,
        split: str | None = None,
        stream_name: str = "video",
        clip_frames: int = 16,
        io_mode: str = "auto",
    ) -> None:
        self._rust = _RustSolidDataset.open(str(dataset_path), io_mode=io_mode)
        self.stream_name = stream_name
        self.clip_frames = int(clip_frames)
        self._is_validation = split in ("validation", "val", "test")
        if split is not None:
            self.record_indices = self._rust.split_indices(split)
        else:
            self.record_indices = list(range(len(self._rust)))

    def __len__(self) -> int:
        return len(self.record_indices)

    def read_clip(self, idx: int, start_frame: int = 0, frame_count: int | None = None) -> dict[str, Any]:
        rec_idx = self.record_indices[idx]
        count = self.clip_frames if frame_count is None else int(frame_count)
        res = self._rust.read_video_slice(
            rec_idx,
            self.stream_name,
            int(start_frame),
            count,
            validation=self._is_validation,
        )
        if res["kind"] == "raw_u8":
            res["frames"] = torch.from_numpy(res["frames"])
        return res

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.read_clip(idx, start_frame=0, frame_count=self.clip_frames)

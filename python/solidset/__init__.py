"""SolidSet: Lossless, training-native solid audio/video dataset format & PyTorch drop-in loader."""

from solidset._solidset import (
    AudioPairPrefetcher,
    MultiAudioPairPrefetcher,
    SolidDataset,
    clone_file_cow,
    host_ram_bytes,
    pack_soundex,
    pack_video,
    sample_weighted,
    start_multi_audio_pair_prefetcher,
    unpack_soundex,
    unpack_video,
)
from solidset.soundex import (
    SOLID_INDEX_NAME,
    SolidSoundExDataLoader,
    SolidSoundExDataset,
    is_solidset_path,
    load_solidset_provenance,
    set_solid_dataset_epoch,
)
from solidset.video import SolidVideoDataset

__all__ = [
    "SOLID_INDEX_NAME",
    "AudioPairPrefetcher",
    "MultiAudioPairPrefetcher",
    "SolidDataset",
    "SolidSoundExDataLoader",
    "SolidSoundExDataset",
    "SolidVideoDataset",
    "clone_file_cow",
    "host_ram_bytes",
    "is_solidset_path",
    "load_solidset_provenance",
    "pack_soundex",
    "pack_video",
    "sample_weighted",
    "set_solid_dataset_epoch",
    "start_multi_audio_pair_prefetcher",
    "unpack_soundex",
    "unpack_video",
]

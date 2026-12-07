use std::path::PathBuf;

use crate::aligned::DataSlice;
use crate::error::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IoMode {
    /// Automatically selects the optimal OS-native backend based on dataset size vs host RAM:
    /// - RAM-fit (<= 70% RAM): macOS `pread pool` / Linux `io_uring (buffered) + fadvise`
    /// - RAM-overflow (> 70% RAM): macOS `pread pool` / Linux `io_uring + O_DIRECT`
    #[default]
    Auto,
    /// Zero-copy `mmap` with `madvise` / `F_RDADVISE` lookahead prefetching.
    Mmap,
    /// Multi-threaded `pread` pool with OS readahead hints.
    Pread,
    /// Bypass OS page cache (`F_NOCACHE` on macOS, `O_DIRECT` on Linux).
    Direct,
    /// Linux `io_uring` over page cache (falls back to `Mmap`/`Pread` on macOS).
    IoUringBuffered,
    /// Linux `io_uring` + `O_DIRECT` with 4 KiB aligned buffers (falls back to `Direct` on macOS).
    IoUringDirect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AccessHint {
    /// Hot training data: benefit from OS page cache / UBC residency when dataset fits in RAM.
    #[default]
    Training,
    /// Validation / one-shot scan: avoid evicting hot training pages (`F_NOCACHE` / `FADV_DONTNEED`).
    Validation,
}

#[derive(Debug, Clone, Copy)]
pub struct ReadRequest {
    pub shard_id: u32,
    pub offset: u64,
    pub len: usize,
    pub hint: AccessHint,
}

#[derive(Debug, Clone)]
pub struct IoConfig {
    pub mode: IoMode,
    /// Queue depth for Linux `io_uring` or concurrent `pread` batch fan-out on macOS.
    pub queue_depth: usize,
    /// Isolate validation reads so they do not evict training pages from OS cache.
    pub isolate_validation_cache: bool,
}

impl Default for IoConfig {
    fn default() -> Self {
        Self {
            mode: IoMode::Auto,
            queue_depth: 128,
            isolate_validation_cache: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ShardOpenSpec {
    pub shard_id: u32,
    pub path: PathBuf,
    pub file_size: u64,
}

/// Platform-native asynchronous / batched storage engine interface.
pub trait StorageEngine: Send + Sync {
    /// Human-readable name of the active OS engine (e.g. `"macos-apfs-mmap"`, `"linux-io_uring-buffered"`).
    fn backend_name(&self) -> &'static str;

    /// Whether this engine bypasses the OS page cache (indicates user-space compressed cache is useful).
    fn bypasses_os_cache(&self) -> bool;

    /// Reads one exact byte range from a shard.
    fn read_at(&self, req: ReadRequest) -> Result<DataSlice>;

    /// Executes a batch of scatter-gather reads using OS-native batching
    /// (`io_uring` single-enter submission on Linux; `F_RDADVISE` + parallel `pread`/`mmap` on macOS).
    fn read_batch(&self, reqs: &[ReadRequest]) -> Result<Vec<DataSlice>>;

    /// Issues an asynchronous OS readahead hint (`F_RDADVISE` / `MADV_WILLNEED` / `POSIX_FADV_WILLNEED`)
    /// ahead of consumption so NVMe DMA overlaps with compute & decoding.
    fn advise_willneed(&self, shard_id: u32, offset: u64, len: usize);

    /// Hints that pages are no longer needed (`MADV_DONTNEED` / `POSIX_FADV_DONTNEED`).
    fn advise_dontneed(&self, shard_id: u32, offset: u64, len: usize);
}

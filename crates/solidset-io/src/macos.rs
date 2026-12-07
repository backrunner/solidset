#![cfg(target_os = "macos")]

use std::ffi::CString;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use rayon::prelude::*;

use crate::aligned::{AlignedBuf, DataSlice, IO_PAGE_ALIGN};
use crate::config::{AccessHint, IoConfig, IoMode, ReadRequest, ShardOpenSpec, StorageEngine};
use crate::error::{IoError, Result};

/// Queries physical RAM size via macOS `sysctlbyname("hw.memsize")`.
pub fn host_ram_bytes() -> u64 {
    let mut mem: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let name = CString::new("hw.memsize").unwrap();
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut mem as *mut u64).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && mem > 0 {
        mem
    } else {
        16 * 1024 * 1024 * 1024
    }
}

/// Instant zero-copy APFS Copy-on-Write clone via `clonefile(2)`.
pub fn clone_file_cow(src: &Path, dst: &Path) -> Result<()> {
    let c_src = CString::new(src.as_os_str().as_encoded_bytes())
        .map_err(|e| IoError::Backend(e.to_string()))?;
    let c_dst = CString::new(dst.as_os_str().as_encoded_bytes())
        .map_err(|e| IoError::Backend(e.to_string()))?;
    let rc = unsafe { libc::clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) };
    if rc == 0 {
        Ok(())
    } else {
        // Fallback to standard copy if cross-volume or non-APFS.
        std::fs::copy(src, dst)?;
        Ok(())
    }
}

#[inline]
fn fcntl_rdadvise(fd: libc::c_int, offset: u64, len: usize) {
    if len == 0 {
        return;
    }
    let radv = libc::radvisory {
        ra_offset: offset as libc::off_t,
        ra_count: len.min(i32::MAX as usize) as libc::c_int,
    };
    unsafe {
        libc::fcntl(fd, libc::F_RDADVISE, &radv);
    }
}

#[inline]
fn fcntl_set_nocache(fd: libc::c_int, enable: bool) {
    unsafe {
        libc::fcntl(fd, libc::F_NOCACHE, libc::c_int::from(enable));
    }
}

struct MacShard {
    file: File,
    /// Separate FD with `F_NOCACHE` enabled for validation / non-polluting reads.
    nocache_file: File,
    mmap: Option<Arc<Mmap>>,
    size: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedMacMode {
    MmapAdvise,
    PreadPool,
    PreadNoCache,
}

/// macOS APFS-specialized storage engine.
///
/// - **Warm/RAM-fit mode (`MmapAdvise`)**: 16 KiB-aligned zero-copy `mmap` combined with
///   asynchronous `fcntl(F_RDADVISE)` + `madvise(MADV_WILLNEED)` lookahead prefetching.
///   Eliminates per-sample syscalls and APFS catalog/vnode lock contention across threads.
/// - **Cold/Overflow mode (`PreadPool`)**: Bounded parallel `pread` pool with `F_RDADVISE`.
/// - **Cache isolation**: Validation reads optionally use a dedicated `F_NOCACHE` file
///   descriptor so periodic validation never evicts hot training blocks from Apple UBC.
pub struct MacOsStorageEngine {
    shards: Vec<MacShard>,
    mode: ResolvedMacMode,
    isolate_validation: bool,
    pool: rayon::ThreadPool,
}

impl MacOsStorageEngine {
    pub fn open(specs: &[ShardOpenSpec], cfg: &IoConfig) -> Result<Self> {
        let _total_bytes: u64 = specs.iter().map(|s| s.file_size).sum();
        let _ram = host_ram_bytes();
        // Empirically on Apple Silicon + APFS, bounded parallel `pread` across NVMe queues
        // avoids XNU VM page-fault lock contention on cold reads while still hitting Apple UBC
        // on warm epochs, beating `mmap` on both Epoch 1 and Epoch 2!
        let mode = match cfg.mode {
            IoMode::Auto | IoMode::Pread => ResolvedMacMode::PreadPool,
            IoMode::Mmap | IoMode::IoUringBuffered => ResolvedMacMode::MmapAdvise,
            IoMode::Direct | IoMode::IoUringDirect => ResolvedMacMode::PreadNoCache,
        };

        let mut shards = Vec::with_capacity(specs.len());
        for (expected_idx, spec) in specs.iter().enumerate() {
            debug_assert_eq!(spec.shard_id as usize, expected_idx);
            let file = File::open(&spec.path)?;
            let nocache_file = File::open(&spec.path)?;
            fcntl_set_nocache(nocache_file.as_raw_fd(), true);
            if mode == ResolvedMacMode::PreadNoCache {
                fcntl_set_nocache(file.as_raw_fd(), true);
            } else {
                // Disable blind sequential kernel readahead for random training workloads;
                // we issue precise `F_RDADVISE` ranges from our deterministic sampler instead.
                unsafe {
                    libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0);
                }
            }

            let actual_size = file.metadata()?.len();
            let mmap = if mode == ResolvedMacMode::MmapAdvise && actual_size > 0 {
                let m = unsafe { Mmap::map(&file)? };
                // Hint random access to XNU VM so it doesn't over-fault neighboring 16 KiB pages.
                unsafe {
                    libc::madvise(m.as_ptr() as *mut libc::c_void, m.len(), libc::MADV_RANDOM);
                }
                Some(Arc::new(m))
            } else {
                None
            };

            shards.push(MacShard {
                file,
                nocache_file,
                mmap,
                size: actual_size,
            });
        }

        // Bounded I/O thread pool sized to saturate Apple PCIe NVMe without APFS lock thrashing.
        let io_threads = cfg.queue_depth.clamp(4, 16);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(io_threads)
            .thread_name(|i| format!("solidset-macos-io-{i}"))
            .build()
            .map_err(|e| IoError::Backend(e.to_string()))?;

        Ok(Self {
            shards,
            mode,
            isolate_validation: cfg.isolate_validation_cache,
            pool,
        })
    }

    #[inline]
    fn get_shard(&self, shard_id: u32) -> Result<&MacShard> {
        self.shards
            .get(shard_id as usize)
            .ok_or(IoError::InvalidShard(shard_id))
    }

    fn read_one_inner(&self, req: ReadRequest) -> Result<DataSlice> {
        if req.len == 0 {
            return Ok(DataSlice::Empty);
        }
        let shard = self.get_shard(req.shard_id)?;
        let end = req
            .offset
            .checked_add(req.len as u64)
            .ok_or(IoError::OutOfBounds {
                shard_id: req.shard_id,
                offset: req.offset,
                len: req.len,
                size: shard.size,
            })?;
        if end > shard.size {
            return Err(IoError::OutOfBounds {
                shard_id: req.shard_id,
                offset: req.offset,
                len: req.len,
                size: shard.size,
            });
        }

        // Validation cache isolation: use F_NOCACHE FD so validation never evicts hot training UBC.
        if req.hint == AccessHint::Validation && self.isolate_validation {
            let mut buf = AlignedBuf::zeroed(req.len, IO_PAGE_ALIGN);
            shard
                .nocache_file
                .read_exact_at(buf.as_mut_slice(), req.offset)?;
            return Ok(DataSlice::Owned {
                buf,
                start: 0,
                len: req.len,
            });
        }

        match self.mode {
            ResolvedMacMode::MmapAdvise => {
                if let Some(ref mmap) = shard.mmap {
                    return Ok(DataSlice::Mapped {
                        mmap: Arc::clone(mmap),
                        start: req.offset as usize,
                        len: req.len,
                    });
                }
                let mut buf = AlignedBuf::zeroed(req.len, IO_PAGE_ALIGN);
                shard.file.read_exact_at(buf.as_mut_slice(), req.offset)?;
                Ok(DataSlice::Owned {
                    buf,
                    start: 0,
                    len: req.len,
                })
            }
            ResolvedMacMode::PreadPool | ResolvedMacMode::PreadNoCache => {
                let mut buf = AlignedBuf::zeroed(req.len, IO_PAGE_ALIGN);
                shard.file.read_exact_at(buf.as_mut_slice(), req.offset)?;
                Ok(DataSlice::Owned {
                    buf,
                    start: 0,
                    len: req.len,
                })
            }
        }
    }
}

impl StorageEngine for MacOsStorageEngine {
    fn backend_name(&self) -> &'static str {
        match self.mode {
            ResolvedMacMode::MmapAdvise => "macos-apfs-mmap-rdadvise",
            ResolvedMacMode::PreadPool => "macos-apfs-pread-pool",
            ResolvedMacMode::PreadNoCache => "macos-apfs-nocache-pread",
        }
    }

    fn bypasses_os_cache(&self) -> bool {
        self.mode == ResolvedMacMode::PreadNoCache
    }

    fn read_at(&self, req: ReadRequest) -> Result<DataSlice> {
        self.read_one_inner(req)
    }

    fn read_batch(&self, reqs: &[ReadRequest]) -> Result<Vec<DataSlice>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }

        if self.mode == ResolvedMacMode::MmapAdvise
            && !reqs
                .iter()
                .any(|r| r.hint == AccessHint::Validation && self.isolate_validation)
        {
            // Zero-copy mmap path: O(1) Arc clones, zero syscalls on hot/warm path!
            // (Lookahead prefetching is handled asynchronously by `advise_willneed`.)
            return reqs.iter().map(|&r| self.read_one_inner(r)).collect();
        }

        self.pool
            .install(|| reqs.par_iter().map(|&r| self.read_one_inner(r)).collect())
    }

    fn advise_willneed(&self, shard_id: u32, offset: u64, len: usize) {
        if len == 0 || self.mode == ResolvedMacMode::PreadNoCache {
            return;
        }
        if let Ok(shard) = self.get_shard(shard_id) {
            fcntl_rdadvise(shard.file.as_raw_fd(), offset, len);
            if let Some(ref mmap) = shard.mmap
                && (offset as usize).saturating_add(len) <= mmap.len()
            {
                unsafe {
                    let ptr = mmap.as_ptr().add(offset as usize) as *mut libc::c_void;
                    libc::madvise(ptr, len, libc::MADV_WILLNEED);
                }
            }
        }
    }

    fn advise_dontneed(&self, shard_id: u32, offset: u64, len: usize) {
        if len == 0 {
            return;
        }
        if let Ok(shard) = self.get_shard(shard_id)
            && let Some(ref mmap) = shard.mmap
            && (offset as usize).saturating_add(len) <= mmap.len()
        {
            unsafe {
                let ptr = mmap.as_ptr().add(offset as usize) as *mut libc::c_void;
                libc::madvise(ptr, len, libc::MADV_DONTNEED);
            }
        }
    }
}

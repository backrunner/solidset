#![cfg(target_os = "linux")]

use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::Arc;

use io_uring::{IoUring, opcode, types};
use memmap2::Mmap;
use parking_lot::Mutex;
use rayon::prelude::*;

use crate::aligned::{AlignedBuf, DataSlice, IO_PAGE_ALIGN};
use crate::config::{AccessHint, IoConfig, IoMode, ReadRequest, ShardOpenSpec, StorageEngine};
use crate::error::{IoError, Result};

/// Queries physical RAM on Linux via `sysconf(_SC_PHYS_PAGES) * _SC_PAGESIZE`.
pub fn host_ram_bytes() -> u64 {
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if pages > 0 && page_size > 0 {
        (pages as u64).saturating_mul(page_size as u64)
    } else {
        16 * 1024 * 1024 * 1024
    }
}

/// Instant Copy-on-Write clone on XFS/Btrfs via `ioctl(FICLONE)`, falling back to regular copy on ext4.
pub fn clone_file_cow(src: &Path, dst: &Path) -> Result<()> {
    // Linux FICLONE ioctl number: _IOW(0x94, 9, int) = 0x40049409
    const FICLONE: libc::c_ulong = 0x4004_9409;
    let src_file = File::open(src)?;
    let dst_file = File::create(dst)?;
    let rc = unsafe { libc::ioctl(dst_file.as_raw_fd(), FICLONE as _, src_file.as_raw_fd()) };
    if rc == 0 {
        Ok(())
    } else {
        drop(dst_file);
        std::fs::copy(src, dst)?;
        Ok(())
    }
}

#[inline]
fn fadvise(fd: libc::c_int, offset: u64, len: usize, advice: libc::c_int) {
    if len == 0 {
        return;
    }
    unsafe {
        libc::posix_fadvise(fd, offset as libc::off_t, len as libc::off_t, advice);
    }
}

#[inline]
fn align_range_4k(offset: u64, len: usize, file_size: u64) -> (u64, usize, usize) {
    let aligned_off = offset & !((IO_PAGE_ALIGN as u64) - 1);
    let lead = (offset - aligned_off) as usize;
    let raw_end = (offset + len as u64).min(file_size);
    let aligned_end = ((raw_end + (IO_PAGE_ALIGN as u64) - 1) & !((IO_PAGE_ALIGN as u64) - 1)).min(
        ((file_size + (IO_PAGE_ALIGN as u64) - 1) & !((IO_PAGE_ALIGN as u64) - 1))
            .max(IO_PAGE_ALIGN as u64),
    );
    let aligned_len = (aligned_end - aligned_off) as usize;
    (aligned_off, aligned_len, lead)
}

struct LinuxShard {
    file: File,
    mmap: Option<Arc<Mmap>>,
    size: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedLinuxMode {
    IoUringBuffered,
    IoUringDirect,
    Mmap,
    Pread,
    PreadDirect,
}

/// Linux NVMe-specialized storage engine featuring native **`io_uring`** (`IOSQE_FIXED_FILE`
/// registered shard descriptors, batched SQ submission, optional `O_DIRECT` 4 KiB aligned bypass,
/// and `POSIX_FADV_WILLNEED` / `POSIX_FADV_DONTNEED` validation cache isolation).
///
/// Automatically falls back to `pread` + `posix_fadvise` if `io_uring` is blocked by container seccomp.
pub struct LinuxStorageEngine {
    shards: Vec<LinuxShard>,
    ring: Option<Mutex<IoUring>>,
    fixed_files_registered: bool,
    mode: ResolvedLinuxMode,
    queue_depth: usize,
    isolate_validation: bool,
    pool: rayon::ThreadPool,
}

impl LinuxStorageEngine {
    pub fn open(specs: &[ShardOpenSpec], cfg: &IoConfig) -> Result<Self> {
        let total_bytes: u64 = specs.iter().map(|s| s.file_size).sum();
        let ram = host_ram_bytes();
        let desired_mode = match cfg.mode {
            IoMode::Auto => {
                if total_bytes <= (ram as f64 * 0.70) as u64 {
                    ResolvedLinuxMode::IoUringBuffered
                } else {
                    ResolvedLinuxMode::IoUringDirect
                }
            }
            IoMode::IoUringBuffered => ResolvedLinuxMode::IoUringBuffered,
            IoMode::IoUringDirect => ResolvedLinuxMode::IoUringDirect,
            IoMode::Mmap => ResolvedLinuxMode::Mmap,
            IoMode::Pread => ResolvedLinuxMode::Pread,
            IoMode::Direct => ResolvedLinuxMode::PreadDirect,
        };

        let use_direct = matches!(
            desired_mode,
            ResolvedLinuxMode::IoUringDirect | ResolvedLinuxMode::PreadDirect
        );

        let mut shards = Vec::with_capacity(specs.len());
        let mut raw_fds = Vec::with_capacity(specs.len());
        for spec in specs {
            let mut opts = OpenOptions::new();
            opts.read(true);
            if use_direct {
                opts.custom_flags(libc::O_DIRECT);
            }
            let file = opts.open(&spec.path)?;
            let actual_size = file.metadata()?.len();
            if !use_direct {
                fadvise(
                    file.as_raw_fd(),
                    0,
                    actual_size as usize,
                    libc::POSIX_FADV_RANDOM,
                );
            }
            let mmap = if desired_mode == ResolvedLinuxMode::Mmap && actual_size > 0 {
                let m = unsafe { Mmap::map(&file)? };
                unsafe {
                    libc::madvise(m.as_ptr() as *mut libc::c_void, m.len(), libc::MADV_RANDOM);
                }
                Some(Arc::new(m))
            } else {
                None
            };
            raw_fds.push(file.as_raw_fd());
            shards.push(LinuxShard {
                file,
                mmap,
                size: actual_size,
            });
        }

        let qd = cfg.queue_depth.clamp(16, 1024).next_power_of_two();
        let mut final_mode = desired_mode;
        let mut ring_opt = None;
        let mut fixed_files_registered = false;

        if matches!(
            desired_mode,
            ResolvedLinuxMode::IoUringBuffered | ResolvedLinuxMode::IoUringDirect
        ) {
            match IoUring::new(qd as u32) {
                Ok(ring) => {
                    if !raw_fds.is_empty() && ring.submitter().register_files(&raw_fds).is_ok() {
                        fixed_files_registered = true;
                    }
                    ring_opt = Some(Mutex::new(ring));
                }
                Err(_) => {
                    // Seccomp / older kernel fallback
                    final_mode = if use_direct {
                        ResolvedLinuxMode::PreadDirect
                    } else {
                        ResolvedLinuxMode::Pread
                    };
                }
            }
        }

        let io_threads = cfg.queue_depth.clamp(4, 32);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(io_threads)
            .thread_name(|i| format!("solidset-linux-io-{i}"))
            .build()
            .map_err(|e| IoError::Backend(e.to_string()))?;

        Ok(Self {
            shards,
            ring: ring_opt,
            fixed_files_registered,
            mode: final_mode,
            queue_depth: qd,
            isolate_validation: cfg.isolate_validation_cache,
            pool,
        })
    }

    #[inline]
    fn get_shard(&self, shard_id: u32) -> Result<&LinuxShard> {
        self.shards
            .get(shard_id as usize)
            .ok_or(IoError::InvalidShard(shard_id))
    }

    fn read_batch_uring(&self, reqs: &[ReadRequest], direct: bool) -> Result<Vec<DataSlice>> {
        let ring_mutex = self.ring.as_ref().expect("uring initialized");
        let mut ring = ring_mutex.lock();

        // Prepare buffers and chunk into submission waves of <= queue_depth.
        let mut results: Vec<Option<DataSlice>> = (0..reqs.len()).map(|_| None).collect();
        let wave_size = self.queue_depth.min(256);

        for chunk_start in (0..reqs.len()).step_by(wave_size) {
            let chunk_end = (chunk_start + wave_size).min(reqs.len());
            let wave = &reqs[chunk_start..chunk_end];

            struct InFlight {
                local_idx: usize,
                shard_id: u32,
                req_offset: u64,
                req_len: usize,
                lead: usize,
                hint: AccessHint,
                buf: AlignedBuf,
            }

            let mut inflight = Vec::with_capacity(wave.len());
            for (local_idx, &req) in wave.iter().enumerate() {
                if req.len == 0 {
                    results[chunk_start + local_idx] = Some(DataSlice::Empty);
                    continue;
                }
                let shard = self.get_shard(req.shard_id)?;
                if req.offset.saturating_add(req.len as u64) > shard.size {
                    return Err(IoError::OutOfBounds {
                        shard_id: req.shard_id,
                        offset: req.offset,
                        len: req.len,
                        size: shard.size,
                    });
                }
                let (io_off, io_len, lead) = if direct {
                    align_range_4k(req.offset, req.len, shard.size)
                } else {
                    (req.offset, req.len, 0)
                };
                let mut buf = AlignedBuf::zeroed(io_len, IO_PAGE_ALIGN);
                let ptr = buf.as_mut_ptr();

                let sqe = if self.fixed_files_registered {
                    opcode::Read::new(types::Fixed(req.shard_id), ptr, io_len as u32)
                        .offset(io_off)
                        .build()
                        .user_data(inflight.len() as u64)
                } else {
                    opcode::Read::new(types::Fd(shard.file.as_raw_fd()), ptr, io_len as u32)
                        .offset(io_off)
                        .build()
                        .user_data(inflight.len() as u64)
                };

                unsafe {
                    ring.submission()
                        .push(&sqe)
                        .map_err(|e| IoError::Backend(format!("io_uring sq push failed: {e}")))?;
                }
                inflight.push(InFlight {
                    local_idx,
                    shard_id: req.shard_id,
                    req_offset: req.offset,
                    req_len: req.len,
                    lead,
                    hint: req.hint,
                    buf,
                });
            }

            if inflight.is_empty() {
                continue;
            }

            let expected = inflight.len();
            ring.submit_and_wait(expected)?;

            let mut statuses = vec![0i32; expected];
            {
                let mut cq = ring.completion();
                for _ in 0..expected {
                    let cqe = cq.next().ok_or_else(|| {
                        IoError::Backend("io_uring completion queue underflow".into())
                    })?;
                    let slot = cqe.user_data() as usize;
                    statuses[slot] = cqe.result();
                }
            }

            for (slot, item) in inflight.into_iter().enumerate() {
                let n = statuses[slot];
                if n < 0 {
                    return Err(IoError::Os(std::io::Error::from_raw_os_error(-n)));
                }
                if (n as usize) < item.lead + item.req_len {
                    return Err(IoError::Backend(format!(
                        "short io_uring read: got {n}, needed {}",
                        item.lead + item.req_len
                    )));
                }
                if !direct
                    && item.hint == AccessHint::Validation
                    && self.isolate_validation
                    && let Ok(shard) = self.get_shard(item.shard_id)
                {
                    fadvise(
                        shard.file.as_raw_fd(),
                        item.req_offset,
                        item.req_len,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
                results[chunk_start + item.local_idx] = Some(DataSlice::Owned {
                    buf: item.buf,
                    start: item.lead,
                    len: item.req_len,
                });
            }
        }

        Ok(results
            .into_iter()
            .map(|o| o.unwrap_or(DataSlice::Empty))
            .collect())
    }

    fn read_one_fallback(&self, req: ReadRequest) -> Result<DataSlice> {
        if req.len == 0 {
            return Ok(DataSlice::Empty);
        }
        let shard = self.get_shard(req.shard_id)?;
        if req.offset.saturating_add(req.len as u64) > shard.size {
            return Err(IoError::OutOfBounds {
                shard_id: req.shard_id,
                offset: req.offset,
                len: req.len,
                size: shard.size,
            });
        }
        if self.mode == ResolvedLinuxMode::Mmap
            && let Some(ref mmap) = shard.mmap
        {
            return Ok(DataSlice::Mapped {
                mmap: Arc::clone(mmap),
                start: req.offset as usize,
                len: req.len,
            });
        }
        let direct = self.mode == ResolvedLinuxMode::PreadDirect;
        let (io_off, io_len, lead) = if direct {
            align_range_4k(req.offset, req.len, shard.size)
        } else {
            (req.offset, req.len, 0)
        };
        let mut buf = AlignedBuf::zeroed(io_len, IO_PAGE_ALIGN);
        let n = shard.file.read_at(buf.as_mut_slice(), io_off)?;
        if n < lead + req.len {
            return Err(IoError::Backend(format!(
                "short pread: got {n}, needed {}",
                lead + req.len
            )));
        }
        if !direct && req.hint == AccessHint::Validation && self.isolate_validation {
            fadvise(
                shard.file.as_raw_fd(),
                req.offset,
                req.len,
                libc::POSIX_FADV_DONTNEED,
            );
        }
        Ok(DataSlice::Owned {
            buf,
            start: lead,
            len: req.len,
        })
    }
}

impl StorageEngine for LinuxStorageEngine {
    fn backend_name(&self) -> &'static str {
        match self.mode {
            ResolvedLinuxMode::IoUringBuffered => "linux-io_uring-buffered",
            ResolvedLinuxMode::IoUringDirect => "linux-io_uring-o_direct",
            ResolvedLinuxMode::Mmap => "linux-mmap",
            ResolvedLinuxMode::Pread => "linux-pread-fadvise",
            ResolvedLinuxMode::PreadDirect => "linux-pread-o_direct",
        }
    }

    fn bypasses_os_cache(&self) -> bool {
        matches!(
            self.mode,
            ResolvedLinuxMode::IoUringDirect | ResolvedLinuxMode::PreadDirect
        )
    }

    fn read_at(&self, req: ReadRequest) -> Result<DataSlice> {
        match self.mode {
            ResolvedLinuxMode::IoUringBuffered => {
                Ok(self.read_batch_uring(&[req], false)?.pop().unwrap())
            }
            ResolvedLinuxMode::IoUringDirect => {
                Ok(self.read_batch_uring(&[req], true)?.pop().unwrap())
            }
            _ => self.read_one_fallback(req),
        }
    }

    fn read_batch(&self, reqs: &[ReadRequest]) -> Result<Vec<DataSlice>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        match self.mode {
            ResolvedLinuxMode::IoUringBuffered => self.read_batch_uring(reqs, false),
            ResolvedLinuxMode::IoUringDirect => self.read_batch_uring(reqs, true),
            ResolvedLinuxMode::Mmap => reqs.iter().map(|&r| self.read_one_fallback(r)).collect(),
            ResolvedLinuxMode::Pread | ResolvedLinuxMode::PreadDirect => {
                if self.mode == ResolvedLinuxMode::Pread {
                    for r in reqs {
                        self.advise_willneed(r.shard_id, r.offset, r.len);
                    }
                }
                self.pool.install(|| {
                    reqs.par_iter()
                        .map(|&r| self.read_one_fallback(r))
                        .collect()
                })
            }
        }
    }

    fn advise_willneed(&self, shard_id: u32, offset: u64, len: usize) {
        if len == 0 || self.bypasses_os_cache() {
            return;
        }
        if let Ok(shard) = self.get_shard(shard_id) {
            fadvise(
                shard.file.as_raw_fd(),
                offset,
                len,
                libc::POSIX_FADV_WILLNEED,
            );
        }
    }

    fn advise_dontneed(&self, shard_id: u32, offset: u64, len: usize) {
        if len == 0 || self.bypasses_os_cache() {
            return;
        }
        if let Ok(shard) = self.get_shard(shard_id) {
            fadvise(
                shard.file.as_raw_fd(),
                offset,
                len,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
}

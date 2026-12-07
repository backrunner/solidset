use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::spec::*;

/// Writes one immutable, 4 KiB-block / 16 KiB-superblock aligned `.sset` shard file.
pub struct ShardWriter {
    path: PathBuf,
    shard_id: u32,
    dataset_uuid: [u8; 16],
    writer: BufWriter<File>,
    cursor: u64,
    record_count: u64,
    payload_bytes: u64,
    hasher: blake3::Hasher,
}

impl ShardWriter {
    pub fn create(
        path: impl AsRef<Path>,
        shard_id: u32,
        dataset_uuid: [u8; 16],
        preallocate_bytes: Option<u64>,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::create(&path)?;

        if let Some(size) = preallocate_bytes {
            preallocate_file(&file, size);
        }

        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
        // Reserve the 16 KiB header region.
        let zeros = vec![0u8; SUPERBLOCK_ALIGN as usize];
        writer.write_all(&zeros)?;

        Ok(Self {
            path,
            shard_id,
            dataset_uuid,
            writer,
            cursor: SUPERBLOCK_ALIGN,
            record_count: 0,
            payload_bytes: 0,
            hasher: blake3::Hasher::new(),
        })
    }

    pub fn shard_id(&self) -> u32 {
        self.shard_id
    }

    pub fn current_size(&self) -> u64 {
        self.cursor
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Pads current write cursor up to `align` bytes.
    pub fn align_to(&mut self, align: u64) -> Result<u64> {
        let target = align_up(self.cursor, align);
        let pad = (target - self.cursor) as usize;
        if pad > 0 {
            let zeros = [0u8; 4096];
            let mut remaining = pad;
            while remaining > 0 {
                let n = remaining.min(zeros.len());
                self.writer.write_all(&zeros[..n])?;
                self.hasher.update(&zeros[..n]);
                remaining -= n;
            }
            self.cursor = target;
        }
        Ok(self.cursor)
    }

    /// Begins a new 4 KiB-aligned record and returns its starting byte offset.
    pub fn begin_record(&mut self) -> Result<u64> {
        self.record_count += 1;
        self.align_to(BLOCK_ALIGN)
    }

    /// Appends raw payload bytes to the current record and returns `(start_offset, len)`.
    pub fn write_payload(&mut self, bytes: &[u8]) -> Result<(u64, u64)> {
        let start = self.cursor;
        self.writer.write_all(bytes)?;
        self.hasher.update(bytes);
        let len = bytes.len() as u64;
        self.cursor += len;
        self.payload_bytes += len;
        Ok((start, len))
    }

    /// Finalizes the shard, writes the verified 16 KiB header, and returns its `ShardEntry`
    /// (with `filename_str_id = 0` to be filled by `IndexBuilder`).
    pub fn finish(mut self) -> Result<ShardEntry> {
        // Align final shard length to BLOCK_ALIGN so trailing O_DIRECT reads never straddle EOF.
        self.align_to(BLOCK_ALIGN)?;
        self.writer.flush()?;

        let mut header = ShardHeader {
            magic: SHARD_MAGIC,
            version: FORMAT_VERSION,
            flags: 0,
            shard_id: self.shard_id,
            block_align: BLOCK_ALIGN as u32,
            superblock_align: SUPERBLOCK_ALIGN as u32,
            _pad0: 0,
            record_count: self.record_count,
            payload_bytes: self.payload_bytes,
            dataset_uuid: self.dataset_uuid,
            header_blake3: [0u8; 32],
        };
        header.header_blake3 = header.compute_checksum();

        let mut file = self.writer.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(bytemuck::bytes_of(&header))?;
        file.flush()?;
        let final_size = self.cursor;
        // Truncate if preallocation overshot the actual final length.
        let _ = file.set_len(final_size);

        let payload_hash = *self.hasher.finalize().as_bytes();
        Ok(ShardEntry {
            file_size: final_size,
            record_count: self.record_count,
            payload_bytes: self.payload_bytes,
            blake3: payload_hash,
            shard_id: self.shard_id,
            filename_str_id: 0,
        })
    }
}

/// Best-effort OS-native contiguous extent preallocation to eliminate APFS / ext4 / XFS fragmentation.
pub fn preallocate_file(file: &File, size: u64) {
    if size == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        let fd = file.as_raw_fd();
        let mut store = libc::fstore_t {
            fst_flags: libc::F_ALLOCATECONTIG | libc::F_ALLOCATEALL,
            fst_posmode: libc::F_PEOFPOSMODE,
            fst_offset: 0,
            fst_length: size as libc::off_t,
            fst_bytesalloc: 0,
        };
        let rc = unsafe { libc::fcntl(fd, libc::F_PREALLOCATE, &mut store) };
        if rc == -1 {
            // Fallback to non-contiguous allocation if disk is fragmented.
            store.fst_flags = libc::F_ALLOCATEALL;
            unsafe {
                libc::fcntl(fd, libc::F_PREALLOCATE, &mut store);
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let fd = file.as_raw_fd();
        unsafe {
            libc::fallocate(fd, 0, 0, size as libc::off_t);
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (file, size);
    }
}

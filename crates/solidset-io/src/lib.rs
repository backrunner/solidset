pub mod aligned;
pub mod config;
pub mod error;

#[cfg(target_os = "macos")]
pub mod macos;

#[cfg(target_os = "linux")]
pub mod linux;

use std::path::Path;
use std::sync::Arc;

pub use aligned::{AlignedBuf, DataSlice, IO_PAGE_ALIGN};
pub use config::{AccessHint, IoConfig, IoMode, ReadRequest, ShardOpenSpec, StorageEngine};
pub use error::{IoError, Result};

/// Opens the best platform-native `StorageEngine` for the current operating system.
pub fn open_storage_engine(
    specs: &[ShardOpenSpec],
    cfg: &IoConfig,
) -> Result<Arc<dyn StorageEngine>> {
    #[cfg(target_os = "macos")]
    {
        Ok(Arc::new(macos::MacOsStorageEngine::open(specs, cfg)?))
    }
    #[cfg(target_os = "linux")]
    {
        Ok(Arc::new(linux::LinuxStorageEngine::open(specs, cfg)?))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (specs, cfg);
        Err(IoError::Backend("unsupported OS target".into()))
    }
}

/// Returns total physical host RAM in bytes (used by `IoMode::Auto`).
pub fn host_ram_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        macos::host_ram_bytes()
    }
    #[cfg(target_os = "linux")]
    {
        linux::host_ram_bytes()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        16 * 1024 * 1024 * 1024
    }
}

/// Zero-copy Copy-on-Write file clone (`clonefile` on APFS, `ioctl(FICLONE)` on XFS/Btrfs).
pub fn clone_file_cow(src: &Path, dst: &Path) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        macos::clone_file_cow(src, dst)
    }
    #[cfg(target_os = "linux")]
    {
        linux::clone_file_cow(src, dst)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        std::fs::copy(src, dst)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::tempdir;

    #[test]
    fn test_platform_storage_engine_modes_and_cow_clone() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("shard_0000.sset");
        let payload: Vec<u8> = (0..(256 * 1024)).map(|i| (i % 251) as u8).collect();
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
        }

        // Test CoW clone
        let cloned = dir.path().join("shard_0000_clone.sset");
        clone_file_cow(&path, &cloned).unwrap();
        assert_eq!(std::fs::read(&cloned).unwrap(), payload);

        let specs = vec![ShardOpenSpec {
            shard_id: 0,
            path: path.clone(),
            file_size: payload.len() as u64,
        }];

        for mode in [IoMode::Auto, IoMode::Mmap, IoMode::Pread, IoMode::Direct] {
            let cfg = IoConfig {
                mode,
                queue_depth: 16,
                isolate_validation_cache: true,
            };
            let engine = open_storage_engine(&specs, &cfg).unwrap();
            println!("Tested backend: {}", engine.backend_name());

            let reqs = vec![
                ReadRequest {
                    shard_id: 0,
                    offset: 17,
                    len: 5000,
                    hint: AccessHint::Training,
                },
                ReadRequest {
                    shard_id: 0,
                    offset: 65536,
                    len: 12345,
                    hint: AccessHint::Validation,
                },
            ];
            engine.advise_willneed(0, 17, 5000);
            let out = engine.read_batch(&reqs).unwrap();
            assert_eq!(out.len(), 2);
            assert_eq!(&*out[0], &payload[17..5017]);
            assert_eq!(&*out[1], &payload[65536..65536 + 12345]);
        }
    }
}

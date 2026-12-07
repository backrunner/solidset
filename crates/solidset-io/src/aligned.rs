use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::Arc;

use memmap2::Mmap;

pub const IO_PAGE_ALIGN: usize = 4096;

/// Heap buffer guaranteed aligned to `align` bytes (4 KiB for `O_DIRECT` / `io_uring`,
/// or 16 KiB for Apple Silicon VM pages).
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
}

// SAFETY: `AlignedBuf` exclusively owns its heap allocation like `Vec<u8>`.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn zeroed(len: usize, align: usize) -> Self {
        let align = align.max(IO_PAGE_ALIGN).next_power_of_two();
        if len == 0 {
            return Self {
                ptr: NonNull::dangling(),
                len: 0,
                align,
            };
        }
        let layout = Layout::from_size_align(len, align).expect("invalid aligned layout");
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).expect("aligned allocation failed");
        Self { ptr, len, align }
    }

    pub fn from_vec_copy(data: &[u8]) -> Self {
        let mut buf = Self::zeroed(data.len(), IO_PAGE_ALIGN);
        buf.as_mut_slice().copy_from_slice(data);
        buf
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.len > 0 {
            let layout = Layout::from_size_align(self.len, self.align).expect("valid layout");
            unsafe {
                dealloc(self.ptr.as_ptr(), layout);
            }
        }
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// Zero-copy or 4KB-aligned read result returned by any `StorageEngine`.
///
/// - When backed by `mmap` (macOS warm UBC / Linux warm page cache), carries an `Arc<Mmap>` slice
///   with **zero data copy**.
/// - When backed by `io_uring` / `O_DIRECT` / `pread`, carries an `AlignedBuf` subslice.
pub enum DataSlice {
    Empty,
    Owned {
        buf: AlignedBuf,
        start: usize,
        len: usize,
    },
    Mapped {
        mmap: Arc<Mmap>,
        start: usize,
        len: usize,
    },
}

impl DataSlice {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            DataSlice::Empty => &[],
            DataSlice::Owned { buf, start, len } => &buf.as_slice()[*start..*start + *len],
            DataSlice::Mapped { mmap, start, len } => &mmap[*start..*start + *len],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            DataSlice::Empty => 0,
            DataSlice::Owned { len, .. } | DataSlice::Mapped { len, .. } => *len,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Deref for DataSlice {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

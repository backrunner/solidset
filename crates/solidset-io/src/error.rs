use thiserror::Error;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("OS I/O error: {0}")]
    Os(#[from] std::io::Error),

    #[error("Invalid shard id {0}")]
    InvalidShard(u32),

    #[error("Read out of bounds: shard {shard_id} offset {offset} len {len} > size {size}")]
    OutOfBounds {
        shard_id: u32,
        offset: u64,
        len: usize,
        size: u64,
    },

    #[error("Backend error: {0}")]
    Backend(String),
}

pub type Result<T> = std::result::Result<T, IoError>;

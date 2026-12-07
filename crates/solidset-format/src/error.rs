use thiserror::Error;

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Invalid magic bytes: expected {expected:?}, got {got:?}")]
    InvalidMagic { expected: [u8; 8], got: [u8; 8] },

    #[error("Unsupported format version: {0}")]
    UnsupportedVersion(u32),

    #[error("Corrupted header or index checksum mismatch")]
    ChecksumMismatch,

    #[error("Out-of-bounds section in index: {0}")]
    OutOfBounds(&'static str),

    #[error("Alignment violation in index section: {0}")]
    Misaligned(&'static str),

    #[error("Invalid enum discriminant for {kind}: {value}")]
    InvalidEnum { kind: &'static str, value: u32 },

    #[error("Compression error: {0}")]
    Compression(String),

    #[error("Invalid dataset state: {0}")]
    InvalidState(String),
}

pub type Result<T> = std::result::Result<T, FormatError>;

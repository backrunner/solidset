use thiserror::Error;

#[derive(Debug, Error)]
pub enum CodecError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Corrupted or truncated encoded stream: {0}")]
    Corrupted(String),

    #[error("Unsupported audio/video format: {0}")]
    Unsupported(String),

    #[error("Compression/decompression backend error: {0}")]
    Backend(String),

    #[error("WAV parse error: {0}")]
    Wav(String),

    #[error("MP4 parse error: {0}")]
    Mp4(String),
}

pub type Result<T> = std::result::Result<T, CodecError>;

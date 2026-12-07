use thiserror::Error;

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("Format error: {0}")]
    Format(#[from] solidset_format::FormatError),

    #[error("Codec error: {0}")]
    Codec(#[from] solidset_codec::CodecError),

    #[error("Storage IO error: {0}")]
    Io(#[from] solidset_io::IoError),

    #[error("Record {0} out of bounds")]
    InvalidRecord(usize),

    #[error("Stream '{name}' not found in record {record_idx}")]
    StreamNotFound { record_idx: usize, name: String },

    #[error("Unsupported stream codec/dtype: {0}")]
    UnsupportedStream(String),

    #[error("Lossless verification failed for record {record_idx} stream '{name}'")]
    VerificationFailed { record_idx: usize, name: String },
}

pub type Result<T> = std::result::Result<T, PipelineError>;

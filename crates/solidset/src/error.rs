use thiserror::Error;

#[derive(Debug, Error)]
pub enum SolidSetError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Format error: {0}")]
    Format(#[from] solidset_format::FormatError),

    #[error("Codec error: {0}")]
    Codec(#[from] solidset_codec::CodecError),

    #[error("Storage IO error: {0}")]
    StorageIo(#[from] solidset_io::IoError),

    #[error("Pipeline error: {0}")]
    Pipeline(#[from] solidset_pipeline::PipelineError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid argument or state: {0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, SolidSetError>;

use bytemuck::{Pod, Zeroable};

use crate::error::{FormatError, Result};

pub const SHARD_MAGIC: [u8; 8] = *b"SSET0001";
pub const INDEX_MAGIC: [u8; 8] = *b"SIDX0001";
pub const FORMAT_VERSION: u32 = 1;

/// 4 KiB physical block alignment (Linux O_DIRECT / ext4 / XFS / APFS allocation block).
pub const BLOCK_ALIGN: u64 = 4096;

/// 16 KiB superblock & header alignment (Apple Silicon VM page size).
pub const SUPERBLOCK_ALIGN: u64 = 16384;

/// Stream flag: uses `VarChunkEntry` table instead of `UniformChunkEntry` table.
pub const STREAM_FLAG_VAR_CHUNKS: u8 = 1 << 0;
/// Stream flag: physical payload is content-deduplicated with an earlier stream.
pub const STREAM_FLAG_DEDUPLICATED: u8 = 1 << 1;
/// Stream flag: payload is stored interleaved across channels (multi-channel audio).
pub const STREAM_FLAG_INTERLEAVED: u8 = 1 << 2;

/// Video / variable chunk flag: this chunk starts on a keyframe (IDR / sync sample).
pub const CHUNK_FLAG_KEYFRAME: u32 = 1 << 0;

#[inline]
pub const fn align_up(value: u64, align: u64) -> u64 {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Modality {
    Audio = 1,
    Video = 2,
    Image = 3,
    Text = 4,
    Tensor = 5,
    Binary = 6,
}

impl Modality {
    pub fn mask(self) -> u8 {
        match self {
            Modality::Audio => 1 << 0,
            Modality::Video => 1 << 1,
            Modality::Image => 1 << 2,
            Modality::Text => 1 << 3,
            Modality::Tensor => 1 << 4,
            Modality::Binary => 1 << 5,
        }
    }

    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::Audio),
            2 => Ok(Self::Video),
            3 => Ok(Self::Image),
            4 => Ok(Self::Text),
            5 => Ok(Self::Tensor),
            6 => Ok(Self::Binary),
            _ => Err(FormatError::InvalidEnum {
                kind: "Modality",
                value: v as u32,
            }),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Split {
    Train = 0,
    Validation = 1,
    Test = 2,
    Other = 3,
}

impl Split {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Train),
            1 => Ok(Self::Validation),
            2 => Ok(Self::Test),
            3 => Ok(Self::Other),
            _ => Err(FormatError::InvalidEnum {
                kind: "Split",
                value: v as u32,
            }),
        }
    }

    pub fn from_str_name(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "train" | "training" => Self::Train,
            "val" | "valid" | "validation" | "dev" => Self::Validation,
            "test" | "eval" | "evaluation" => Self::Test,
            _ => Self::Other,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
            Self::Other => "other",
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleDtype {
    F32 = 1,
    I16 = 2,
    I24 = 3,
    I32 = 4,
    U8 = 5,
    Bitstream = 6,
    F16 = 7,
    Utf8 = 8,
}

impl SampleDtype {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::F32),
            2 => Ok(Self::I16),
            3 => Ok(Self::I24),
            4 => Ok(Self::I32),
            5 => Ok(Self::U8),
            6 => Ok(Self::Bitstream),
            7 => Ok(Self::F16),
            8 => Ok(Self::Utf8),
            _ => Err(FormatError::InvalidEnum {
                kind: "SampleDtype",
                value: v as u32,
            }),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodecId {
    /// Raw uncompressed or pre-compressed bitstream stored bit-for-bit verbatim.
    RawPassthrough = 0,
    /// 100% bit-exact lossless sub-frame adaptive IEEE-754 f32 audio codec.
    AudioF32Framed = 1,
    /// 100% bit-exact lossless sub-frame signed 16-bit PCM audio codec.
    AudioI16Framed = 2,
    /// 100% bit-exact lossless sub-frame signed 24-bit PCM audio codec.
    AudioI24Framed = 3,
    /// 100% bit-exact lossless co-packed `(clean, degraded)` joint audio-pair sub-frame codec
    /// with cross-stream predictive decorrelation and single-I/O crop-pushdown.
    AudioF32PairFramed = 4,
    /// 100% bit-exact lossless demuxed GOP-indexed compressed video bitstream (H.264/HEVC/AV1/VP9).
    VideoGopBitstream = 10,
    /// 100% bit-exact lossless raw video frame GOP codec (spatial + temporal delta + Zstd).
    VideoRawLosslessGop = 11,
    /// General lossless Zstd blob (with optional shared dictionary).
    ZstdBlob = 20,
}

impl CodecId {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::RawPassthrough),
            1 => Ok(Self::AudioF32Framed),
            2 => Ok(Self::AudioI16Framed),
            3 => Ok(Self::AudioI24Framed),
            4 => Ok(Self::AudioF32PairFramed),
            10 => Ok(Self::VideoGopBitstream),
            11 => Ok(Self::VideoRawLosslessGop),
            20 => Ok(Self::ZstdBlob),
            _ => Err(FormatError::InvalidEnum {
                kind: "CodecId",
                value: v as u32,
            }),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColumnType {
    StrDict = 1,
    I64 = 2,
    F64 = 3,
    Bool = 4,
}

impl ColumnType {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::StrDict),
            2 => Ok(Self::I64),
            3 => Ok(Self::F64),
            4 => Ok(Self::Bool),
            _ => Err(FormatError::InvalidEnum {
                kind: "ColumnType",
                value: v as u32,
            }),
        }
    }
}

/// On-disk header at offset 0 of every `shard_XXXX.sset` file (padded to `SUPERBLOCK_ALIGN`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ShardHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub shard_id: u32,
    pub block_align: u32,
    pub superblock_align: u32,
    pub _pad0: u32,
    pub record_count: u64,
    pub payload_bytes: u64,
    pub dataset_uuid: [u8; 16],
    pub header_blake3: [u8; 32],
}

const _: () = assert!(std::mem::size_of::<ShardHeader>() == 96);

impl ShardHeader {
    pub fn compute_checksum(&self) -> [u8; 32] {
        let mut copy = *self;
        copy.header_blake3 = [0u8; 32];
        *blake3::hash(bytemuck::bytes_of(&copy)).as_bytes()
    }

    pub fn verify(&self) -> Result<()> {
        if self.magic != SHARD_MAGIC {
            return Err(FormatError::InvalidMagic {
                expected: SHARD_MAGIC,
                got: self.magic,
            });
        }
        if self.version != FORMAT_VERSION {
            return Err(FormatError::UnsupportedVersion(self.version));
        }
        if self.compute_checksum() != self.header_blake3 {
            return Err(FormatError::ChecksumMismatch);
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SectionSpan {
    pub offset: u64,
    pub byte_len: u64,
    pub count: u64,
}

const _: () = assert!(std::mem::size_of::<SectionSpan>() == 24);

/// On-disk header at offset 0 of `meta.sidx`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct IndexHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub dataset_uuid: [u8; 16],
    pub body_blake3: [u8; 32],
    pub total_uncompressed_bytes: u64,
    pub total_compressed_bytes: u64,
    pub shards: SectionSpan,
    pub records: SectionSpan,
    pub streams: SectionSpan,
    pub uniform_chunks: SectionSpan,
    pub var_chunks: SectionSpan,
    pub string_offsets: SectionSpan,
    pub string_bytes: SectionSpan,
    pub entities: SectionSpan,
    pub entity_blobs: SectionSpan,
    pub columns: SectionSpan,
    pub column_data: SectionSpan,
    pub extra_blobs: SectionSpan,
    pub dataset_meta: SectionSpan,
}

const _: () = assert!(std::mem::size_of::<IndexHeader>() == 80 + 13 * 24);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ShardEntry {
    pub file_size: u64,
    pub record_count: u64,
    pub payload_bytes: u64,
    pub blake3: [u8; 32],
    pub shard_id: u32,
    pub filename_str_id: u32,
}

const _: () = assert!(std::mem::size_of::<ShardEntry>() == 64);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RecordEntry {
    pub byte_offset: u64,
    pub record_idx: u32,
    pub record_id_str_id: u32,
    pub shard_id: u32,
    pub byte_len: u32,
    pub first_stream_idx: u32,
    pub entity_idx: u32,
    pub sampling_weight: f32,
    pub _pad0: u32,
    pub stream_count: u16,
    pub flags: u16,
    pub split: u8,
    pub modality_mask: u8,
    pub _pad1: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<RecordEntry>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct StreamEntry {
    pub data_offset: u64,
    pub data_len: u64,
    pub total_units: u64,
    pub blake3: [u8; 32],
    pub name_str_id: u32,
    pub shard_id: u32,
    pub rate_num: u32,
    pub rate_den: u32,
    pub dim0: u32,
    pub dim1: u32,
    pub frame_units: u32,
    pub first_chunk_idx: u32,
    pub chunk_count: u32,
    pub extra_offset: u32,
    pub extra_len: u32,
    pub modality: u8,
    pub codec_id: u8,
    pub dtype: u8,
    pub flags: u8,
}

const _: () = assert!(std::mem::size_of::<StreamEntry>() == 104);

/// Variable-unit chunk entry (used for video GOPs or >4 GiB streams).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VarChunkEntry {
    pub rel_offset: u64,
    pub pts_start: i64,
    pub byte_len: u32,
    pub unit_start: u32,
    pub unit_count: u32,
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<VarChunkEntry>() == 32);

/// Normalized entity entry (e.g., deduplicated per-track source metadata stored Zstd-compressed).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct EntityEntry {
    pub key_str_id: u32,
    pub blob_offset: u32,
    pub compressed_len: u32,
    pub uncompressed_len: u32,
}

const _: () = assert!(std::mem::size_of::<EntityEntry>() == 16);

/// Column descriptor in the columnar typed attribute table.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ColumnDesc {
    pub data_offset: u64,
    pub data_len: u64,
    pub name_str_id: u32,
    pub col_type: u8,
    pub _pad: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<ColumnDesc>() == 24);

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{CodecError, Result};

#[derive(Debug, Clone)]
pub enum WavSamples {
    F32(Vec<f32>),
    I16(Vec<i16>),
}

/// Exact RIFF/WAVE framing preserved verbatim so `solidset unpack` can restore
/// **byte-for-byte SHA-256 identical** `.wav` files (including libsndfile `fact`/`PEAK` chunks).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WavFraming {
    pub prefix: Vec<u8>,
    pub suffix: Vec<u8>,
}

/// Paired WAV framing stored compactly inside `StreamEntry.extra_blob` for joint audio pairs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PairedWavExtra {
    pub clean_blake3: [u8; 32],
    pub degraded_blake3: [u8; 32],
    pub clean_framing: WavFraming,
    pub degraded_framing: WavFraming,
}

impl PairedWavExtra {
    /// Compact binary encoding (~208 bytes) for `StreamEntry.extra_blob`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            64 + 16
                + self.clean_framing.prefix.len()
                + self.clean_framing.suffix.len()
                + self.degraded_framing.prefix.len()
                + self.degraded_framing.suffix.len(),
        );
        out.extend_from_slice(&self.clean_blake3);
        out.extend_from_slice(&self.degraded_blake3);
        for slice in [
            &self.clean_framing.prefix,
            &self.clean_framing.suffix,
            &self.degraded_framing.prefix,
            &self.degraded_framing.suffix,
        ] {
            out.extend_from_slice(&(slice.len() as u32).to_le_bytes());
            out.extend_from_slice(slice);
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 64 + 16 {
            return Err(CodecError::Corrupted("PairedWavExtra too short".into()));
        }
        let clean_blake3: [u8; 32] = bytes[0..32].try_into().unwrap();
        let degraded_blake3: [u8; 32] = bytes[32..64].try_into().unwrap();
        let mut pos = 64usize;
        let mut parts: [Vec<u8>; 4] = Default::default();
        for slot in &mut parts {
            if pos + 4 > bytes.len() {
                return Err(CodecError::Corrupted("PairedWavExtra truncated".into()));
            }
            let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + len > bytes.len() {
                return Err(CodecError::Corrupted("PairedWavExtra slice OOB".into()));
            }
            *slot = bytes[pos..pos + len].to_vec();
            pos += len;
        }
        let [cp, cs, dp, ds] = parts;
        Ok(Self {
            clean_blake3,
            degraded_blake3,
            clean_framing: WavFraming {
                prefix: cp,
                suffix: cs,
            },
            degraded_framing: WavFraming {
                prefix: dp,
                suffix: ds,
            },
        })
    }
}

#[derive(Debug, Clone)]
pub struct WavAudio {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub samples: WavSamples,
    pub framing: WavFraming,
}

/// Fast pure-Rust WAV reader supporting IEEE Float32 (format 3), PCM16/24 (format 1),
/// and WAVE_FORMAT_EXTENSIBLE (0xFFFE). Captures exact RIFF header/footer bytes for
/// byte-identical lossless unpacking.
pub fn read_wav_file(path: impl AsRef<Path>) -> Result<WavAudio> {
    let mut file = File::open(path)?;
    let meta = file.metadata()?;
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.read_to_end(&mut buf)?;
    parse_wav_bytes(&buf)
}

pub fn parse_wav_bytes(data: &[u8]) -> Result<WavAudio> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(CodecError::Wav("not a RIFF/WAVE file".into()));
    }

    let mut pos = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_span: Option<(usize, usize)> = None;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(chunk_size).min(data.len());
        let payload = &data[payload_start..payload_end];

        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return Err(CodecError::Wav("fmt chunk too short".into()));
            }
            let mut fmt_tag = u16::from_le_bytes(payload[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(payload[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(payload[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(payload[14..16].try_into().unwrap());
            if fmt_tag == 0xFFFE && payload.len() >= 40 {
                fmt_tag = u16::from_le_bytes(payload[24..26].try_into().unwrap());
            }
            audio_format = Some(fmt_tag);
        } else if chunk_id == b"data" {
            data_span = Some((payload_start, payload_end));
        }

        pos = payload_start + chunk_size + (chunk_size & 1);
    }

    let fmt = audio_format.ok_or_else(|| CodecError::Wav("missing fmt chunk".into()))?;
    let (d_start, d_end) = data_span.ok_or_else(|| CodecError::Wav("missing data chunk".into()))?;
    let raw = &data[d_start..d_end];
    let framing = WavFraming {
        prefix: data[..d_start].to_vec(),
        suffix: data[d_end..].to_vec(),
    };

    match (fmt, bits_per_sample) {
        (3, 32) => {
            if !raw.len().is_multiple_of(4) {
                return Err(CodecError::Wav("f32 data length not multiple of 4".into()));
            }
            let mut out = Vec::with_capacity(raw.len() / 4);
            for &c in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(c));
            }
            Ok(WavAudio {
                sample_rate,
                channels,
                bits_per_sample,
                samples: WavSamples::F32(out),
                framing,
            })
        }
        (1, 16) => {
            if !raw.len().is_multiple_of(2) {
                return Err(CodecError::Wav("i16 data length not multiple of 2".into()));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &c in raw.as_chunks::<2>().0 {
                out.push(i16::from_le_bytes(c));
            }
            Ok(WavAudio {
                sample_rate,
                channels,
                bits_per_sample,
                samples: WavSamples::I16(out),
                framing,
            })
        }
        (1, 24) => {
            if !raw.len().is_multiple_of(3) {
                return Err(CodecError::Wav("i24 data length not multiple of 3".into()));
            }
            const SCALE: f32 = 1.0 / 8388608.0;
            let mut out = Vec::with_capacity(raw.len() / 3);
            for &c in raw.as_chunks::<3>().0 {
                let sign = if (c[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                let v = i32::from_le_bytes([c[0], c[1], c[2], sign]);
                out.push((v as f32) * SCALE);
            }
            Ok(WavAudio {
                sample_rate,
                channels,
                bits_per_sample,
                samples: WavSamples::F32(out),
                framing,
            })
        }
        _ => Err(CodecError::Wav(format!(
            "unsupported WAV format tag={fmt}, bits={bits_per_sample}"
        ))),
    }
}

/// Writes an `f32` WAV file. If `framing` contains the captured original RIFF prefix/suffix,
/// reproduces the **exact byte-for-byte original `.wav` file** (identical SHA-256).
pub fn write_wav_f32_file(
    path: impl AsRef<Path>,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    framing: Option<&WavFraming>,
) -> Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = File::create(path)?;
    let pcm_bytes: &[u8] = bytemuck::cast_slice(samples);
    if let Some(fr) = framing
        && !fr.prefix.is_empty()
    {
        f.write_all(&fr.prefix)?;
        f.write_all(pcm_bytes)?;
        f.write_all(&fr.suffix)?;
        return Ok(());
    }

    // Standard IEEE Float32 RIFF/WAVE header fallback.
    let data_len = pcm_bytes.len() as u32;
    let riff_len = 4 + 24 + 8 + data_len;
    let byte_rate = sample_rate * (channels as u32) * 4;
    let block_align = channels * 4;
    let mut hdr = Vec::with_capacity(44);
    hdr.extend_from_slice(b"RIFF");
    hdr.extend_from_slice(&riff_len.to_le_bytes());
    hdr.extend_from_slice(b"WAVE");
    hdr.extend_from_slice(b"fmt ");
    hdr.extend_from_slice(&16u32.to_le_bytes());
    hdr.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    hdr.extend_from_slice(&channels.to_le_bytes());
    hdr.extend_from_slice(&sample_rate.to_le_bytes());
    hdr.extend_from_slice(&byte_rate.to_le_bytes());
    hdr.extend_from_slice(&block_align.to_le_bytes());
    hdr.extend_from_slice(&32u16.to_le_bytes());
    hdr.extend_from_slice(b"data");
    hdr.extend_from_slice(&data_len.to_le_bytes());
    f.write_all(&hdr)?;
    f.write_all(pcm_bytes)?;
    Ok(())
}

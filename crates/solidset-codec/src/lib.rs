pub mod audio;
pub mod error;
pub mod lpc;
pub mod rice;
pub mod simd;
pub mod video;
pub mod wav;

pub use audio::{
    CompressionProfile, DEFAULT_AUDIO_FRAME_SAMPLES, EncodedFramedAudio, EncodedFramedAudioPair,
    decode_audio_f32_full, decode_audio_f32_pair_full, decode_audio_f32_pair_slice_into,
    decode_audio_f32_slice, decode_audio_f32_slice_into, decode_audio_i16_slice,
    encode_audio_f32_framed, encode_audio_f32_pair_framed, encode_audio_i16_framed,
};
pub use error::{CodecError, Result};
pub use simd::scale_f32_inplace;
pub use video::{
    DecodedVideoPacket, EncodedRawVideo, EncodedVideoGopStream, VideoPacketMeta, VideoTrackExtra,
    decode_raw_video_u8_slice, encode_raw_video_u8_gop, mux_video_packets_to_mp4,
    pack_mp4_video_lossless, unpack_video_gop_chunks,
};
pub use wav::{
    PairedWavExtra, WavAudio, WavFraming, WavSamples, parse_wav_bytes, read_wav_file,
    write_wav_f32_file,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_exact_audio_f32_single_and_joint_paired() {
        let n = 44100;
        let left: Vec<f32> = (0..n)
            .map(|i| {
                let v = ((i as f32 * 0.05).sin() * 20000.0).round() as i16;
                (v as f32) / 32768.0
            })
            .collect();
        let right: Vec<f32> = (0..n)
            .map(|i| {
                let v = ((i as f32 * 0.03 + 0.4).cos() * 18000.0).round() as i16;
                (v as f32) / 32768.0
            })
            .collect();
        let mid: Vec<f32> = left
            .iter()
            .zip(&right)
            .map(|(&l, &r)| (l + r) * std::f32::consts::FRAC_1_SQRT_2)
            .collect();
        let mut degraded: Vec<f32> = left
            .iter()
            .enumerate()
            .map(|(i, &c)| c * 0.96 + (i as f32 * 0.21).sin() * 0.015)
            .collect();
        degraded[100] = -0.0_f32;
        degraded[101] = f32::from_bits(1);

        for (name, signal) in [
            ("left_i16", &left),
            ("mid_inv_sqrt2", &mid),
            ("degraded_f32", &degraded),
        ] {
            let enc =
                encode_audio_f32_framed(signal, 1, 8192, CompressionProfile::Balanced).unwrap();
            let full =
                decode_audio_f32_full(&enc.payload, &enc.chunk_end_offsets, 1, enc.total_units)
                    .unwrap();
            for (i, (&a, &b)) in full.iter().zip(signal.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{name} mismatch at {i}");
            }
        }

        // Joint paired encode + zero-alloc cropped decode!
        let pair_enc =
            encode_audio_f32_pair_framed(&left, &degraded, 1, 8192, CompressionProfile::Balanced)
                .unwrap();
        let (full_c, full_d) = decode_audio_f32_pair_full(
            &pair_enc.payload,
            &pair_enc.chunk_end_offsets,
            1,
            pair_enc.total_units,
        )
        .unwrap();
        for i in 0..n {
            assert_eq!(full_c[i].to_bits(), left[i].to_bits());
            assert_eq!(full_d[i].to_bits(), degraded[i].to_bits());
        }

        // Cropped slice pushdown with gain = 1.0
        let start = 12345usize;
        let len = 15000usize;
        let ff = start / 8192;
        let lf = (start + len - 1) / 8192;
        let b0 = if ff == 0 {
            0
        } else {
            pair_enc.chunk_end_offsets[ff - 1] as usize
        };
        let b1 = pair_enc.chunk_end_offsets[lf] as usize;
        let mut out_d = vec![0.0_f32; len];
        let mut out_c = vec![0.0_f32; len];
        decode_audio_f32_pair_slice_into(
            &pair_enc.payload[b0..b1],
            &pair_enc.chunk_end_offsets,
            ff,
            lf - ff + 1,
            1,
            start - ff * 8192,
            len,
            1.0,
            &mut out_d,
            &mut out_c,
        )
        .unwrap();
        for i in 0..len {
            assert_eq!(out_c[i].to_bits(), left[start + i].to_bits());
            assert_eq!(out_d[i].to_bits(), degraded[start + i].to_bits());
        }

        // Edge case: trailing 1-sample subframe (`8192 + 1 = 8193` samples, triggers order=0 LPC!)
        let tail_len = 8193;
        let pair_tail = encode_audio_f32_pair_framed(
            &left[..tail_len],
            &degraded[..tail_len],
            1,
            8192,
            CompressionProfile::Balanced,
        )
        .unwrap();
        let (tc, td) = decode_audio_f32_pair_full(
            &pair_tail.payload,
            &pair_tail.chunk_end_offsets,
            1,
            pair_tail.total_units,
        )
        .unwrap();
        for i in 0..tail_len {
            assert_eq!(tc[i].to_bits(), left[i].to_bits());
            assert_eq!(td[i].to_bits(), degraded[i].to_bits());
        }
    }

    #[test]
    fn bit_exact_raw_video_gop_slice() {
        let (t, w, h, c) = (20u32, 32u32, 24u32, 3u32);
        let fb = (w * h * c) as usize;
        let mut raw = vec![0u8; (t as usize) * fb];
        for f in 0..t as usize {
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let p = f * fb + (y * w as usize + x) * 3;
                    raw[p] = ((x * 4 + f * 3) & 0xFF) as u8;
                    raw[p + 1] = ((y * 5 + f) & 0xFF) as u8;
                    raw[p + 2] = ((x + y + f * 2) & 0xFF) as u8;
                }
            }
        }
        let enc =
            encode_raw_video_u8_gop(&raw, t, w, h, c, 8, CompressionProfile::Balanced).unwrap();
        assert_eq!(enc.chunks.len(), 3);
        let sub_chunks = &enc.chunks[0..2];
        let b_start = sub_chunks[0].rel_offset as usize;
        let b_end = (sub_chunks[1].rel_offset + sub_chunks[1].byte_len as u64) as usize;
        let decoded =
            decode_raw_video_u8_slice(&enc.payload[b_start..b_end], sub_chunks, w, h, c, 6, 8)
                .unwrap();
        assert_eq!(decoded, &raw[6 * fb..14 * fb]);
    }

    #[test]
    fn bit_exact_mp4_gop_demux_and_remux_roundtrip() {
        let pkts: Vec<DecodedVideoPacket> = (0..6u8)
            .map(|i| DecodedVideoPacket {
                meta: VideoPacketMeta {
                    pts: (i as i64) * 1001,
                    dts: (i as i64) * 1001,
                    duration: 1001,
                    byte_len: (40 + (i as usize) * 11) as u32,
                    is_keyframe: i == 0 || i == 3,
                },
                data: vec![0xA0 + i; 40 + (i as usize) * 11],
            })
            .collect();

        // Minimal avc1 stsd sample entry (width=640, height=360)
        let mut avc1 = vec![0u8; 86];
        avc1[0..4].copy_from_slice(&86u32.to_be_bytes());
        avc1[4..8].copy_from_slice(b"avc1");
        avc1[32..34].copy_from_slice(&640u16.to_be_bytes());
        avc1[34..36].copy_from_slice(&360u16.to_be_bytes());

        let extra = VideoTrackExtra {
            codec_fourcc: "avc1".into(),
            width: 640,
            height: 360,
            timescale: 30000,
            total_frames: 6,
            duration_ticks: 6006,
            stsd_entry: avc1,
        };

        let mp4 = mux_video_packets_to_mp4(&extra, &pkts);
        let packed = pack_mp4_video_lossless(&mp4).unwrap();
        assert_eq!(packed.extra.codec_fourcc, "avc1");
        assert_eq!((packed.extra.width, packed.extra.height), (640, 360));
        assert_eq!(packed.chunks.len(), 2);

        let unpacked = unpack_video_gop_chunks(&packed.payload, &packed.chunks).unwrap();
        assert_eq!(unpacked.len(), 6);
        for (a, b) in unpacked.iter().zip(pkts.iter()) {
            assert_eq!(a.data, b.data);
            assert_eq!(a.meta.pts, b.meta.pts);
            assert_eq!(a.meta.is_keyframe, b.meta.is_keyframe);
        }
    }
}

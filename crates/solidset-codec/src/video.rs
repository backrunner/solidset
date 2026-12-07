use serde::{Deserialize, Serialize};
use solidset_format::{CHUNK_FLAG_KEYFRAME, VarChunkEntry};

use crate::audio::CompressionProfile;
use crate::error::{CodecError, Result};

/// Codec initialization metadata stored in `StreamEntry.extra_blob` for MP4/ISOBMFF video streams.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoTrackExtra {
    pub codec_fourcc: String,
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub total_frames: u32,
    pub duration_ticks: u64,
    /// Raw `stsd` sample entry box payload (contains `avcC`, `hvcC`, `av1C`, `vpcC`, etc.)
    /// needed by FFmpeg/PyAV/VideoToolbox/NVDEC to initialize the decoder without re-parsing an MP4.
    pub stsd_entry: Vec<u8>,
}

/// Per-packet timing & framing descriptor packed at the start of every GOP chunk in `.sset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoPacketMeta {
    pub pts: i64,
    pub dts: i64,
    pub duration: u32,
    pub byte_len: u32,
    pub is_keyframe: bool,
}

#[derive(Debug, Clone)]
pub struct DecodedVideoPacket {
    pub meta: VideoPacketMeta,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct EncodedVideoGopStream {
    pub payload: Vec<u8>,
    pub chunks: Vec<VarChunkEntry>,
    pub extra: VideoTrackExtra,
    pub raw_blake3: [u8; 32],
}

/// Demuxes an MP4/MOV/ISOBMFF file in pure Rust and repacks its video track into
/// **100% bit-exact lossless, keyframe-aligned GOP chunks** with zero re-encoding.
///
/// Random temporal clip access `[start_frame .. end_frame)` snaps to the enclosing keyframe GOP
/// and reads ONLY those contiguous bytes in a single disk I/O!
pub fn pack_mp4_video_lossless(mp4_bytes: &[u8]) -> Result<EncodedVideoGopStream> {
    let moov =
        find_box(mp4_bytes, b"moov").ok_or_else(|| CodecError::Mp4("missing moov box".into()))?;

    // Find the first `trak` with handler_type == `vide`.
    let mut track_box: Option<&[u8]> = None;
    for (fourcc, body) in iter_boxes(moov) {
        if &fourcc == b"trak"
            && let Some(mdia) = find_box(body, b"mdia")
            && let Some(hdlr) = find_box(mdia, b"hdlr")
            && hdlr.len() >= 12
            && &hdlr[8..12] == b"vide"
        {
            track_box = Some(body);
            break;
        }
    }
    let trak = track_box.ok_or_else(|| CodecError::Mp4("no video track found in MP4".into()))?;
    let mdia = find_box(trak, b"mdia").ok_or_else(|| CodecError::Mp4("missing mdia".into()))?;
    let mdhd = find_box(mdia, b"mdhd").ok_or_else(|| CodecError::Mp4("missing mdhd".into()))?;
    let (timescale, duration_ticks) = parse_mdhd(mdhd)?;

    let minf = find_box(mdia, b"minf").ok_or_else(|| CodecError::Mp4("missing minf".into()))?;
    let stbl = find_box(minf, b"stbl").ok_or_else(|| CodecError::Mp4("missing stbl".into()))?;

    let stsd = find_box(stbl, b"stsd").ok_or_else(|| CodecError::Mp4("missing stsd".into()))?;
    let (codec_fourcc, width, height, stsd_entry) = parse_stsd_video(stsd)?;

    let stsz = find_box(stbl, b"stsz").ok_or_else(|| CodecError::Mp4("missing stsz".into()))?;
    let sample_sizes = parse_stsz(stsz)?;
    let num_samples = sample_sizes.len();
    if num_samples == 0 {
        return Err(CodecError::Mp4("video track contains zero samples".into()));
    }

    let stsc = find_box(stbl, b"stsc").ok_or_else(|| CodecError::Mp4("missing stsc".into()))?;
    let stsc_entries = parse_stsc(stsc)?;

    let chunk_offsets = if let Some(stco) = find_box(stbl, b"stco") {
        parse_stco(stco)?
    } else if let Some(co64) = find_box(stbl, b"co64") {
        parse_co64(co64)?
    } else {
        return Err(CodecError::Mp4("missing stco/co64 box".into()));
    };

    let sample_offsets = compute_sample_offsets(&sample_sizes, &stsc_entries, &chunk_offsets)?;

    let stts = find_box(stbl, b"stts").ok_or_else(|| CodecError::Mp4("missing stts".into()))?;
    let durations = parse_stts(stts, num_samples)?;

    let ctts_offsets = if let Some(ctts) = find_box(stbl, b"ctts") {
        parse_ctts(ctts, num_samples)?
    } else {
        vec![0i64; num_samples]
    };

    let mut is_keyframe = vec![false; num_samples];
    if let Some(stss) = find_box(stbl, b"stss") {
        for sample_1based in parse_stss(stss)? {
            if sample_1based >= 1 && (sample_1based as usize) <= num_samples {
                is_keyframe[sample_1based as usize - 1] = true;
            }
        }
        // Always guarantee frame 0 starts a GOP.
        is_keyframe[0] = true;
    } else {
        // No stss box in ISO/IEC 14496-12 means every sample is an all-intra sync sample!
        is_keyframe.fill(true);
    }

    // Build per-sample DTS/PTS.
    let mut dts_vec = Vec::with_capacity(num_samples);
    let mut cur_dts = 0i64;
    for &dur in &durations {
        dts_vec.push(cur_dts);
        cur_dts += dur as i64;
    }

    // Group samples into keyframe-aligned GOP chunks.
    let mut gop_starts = Vec::new();
    for (idx, &kf) in is_keyframe.iter().enumerate() {
        if kf {
            gop_starts.push(idx);
        }
    }
    if gop_starts.is_empty() {
        gop_starts.push(0);
    }

    let mut payload = Vec::new();
    let mut chunks = Vec::with_capacity(gop_starts.len());
    let mut raw_hasher = blake3::Hasher::new();

    for (g_idx, &start_sample) in gop_starts.iter().enumerate() {
        let end_sample = if g_idx + 1 < gop_starts.len() {
            gop_starts[g_idx + 1]
        } else {
            num_samples
        };
        let count = end_sample - start_sample;
        let rel_offset = payload.len() as u64;
        let pts_start = dts_vec[start_sample] + ctts_offsets[start_sample];

        // GOP chunk binary layout:
        // [packet_count: u32]
        // [packet_count * 25 bytes: pts(i64), dts(i64), duration(u32), byte_len(u32), flags(u8)]
        // [concatenated bit-exact compressed packet payloads]
        payload.extend_from_slice(&(count as u32).to_le_bytes());
        for s in start_sample..end_sample {
            let pts = dts_vec[s] + ctts_offsets[s];
            let dts = dts_vec[s];
            let dur = durations[s];
            let len = sample_sizes[s];
            let fl = u8::from(is_keyframe[s]);
            payload.extend_from_slice(&pts.to_le_bytes());
            payload.extend_from_slice(&dts.to_le_bytes());
            payload.extend_from_slice(&dur.to_le_bytes());
            payload.extend_from_slice(&len.to_le_bytes());
            payload.push(fl);
        }
        for s in start_sample..end_sample {
            let off = sample_offsets[s] as usize;
            let len = sample_sizes[s] as usize;
            if off + len > mp4_bytes.len() {
                return Err(CodecError::Mp4(format!(
                    "sample {s} out of file bounds ({off} + {len} > {})",
                    mp4_bytes.len()
                )));
            }
            let pkt = &mp4_bytes[off..off + len];
            raw_hasher.update(pkt);
            payload.extend_from_slice(pkt);
        }

        let byte_len = (payload.len() as u64 - rel_offset) as u32;
        chunks.push(VarChunkEntry {
            rel_offset,
            pts_start,
            byte_len,
            unit_start: start_sample as u32,
            unit_count: count as u32,
            flags: CHUNK_FLAG_KEYFRAME,
        });
    }

    Ok(EncodedVideoGopStream {
        payload,
        chunks,
        extra: VideoTrackExtra {
            codec_fourcc,
            width,
            height,
            timescale,
            total_frames: num_samples as u32,
            duration_ticks,
            stsd_entry,
        },
        raw_blake3: *raw_hasher.finalize().as_bytes(),
    })
}

/// Unpacks one or more contiguous GOP chunks read from `.sset` back into bit-exact packets.
pub fn unpack_video_gop_chunks(
    slice_bytes: &[u8],
    chunks: &[VarChunkEntry],
) -> Result<Vec<DecodedVideoPacket>> {
    if chunks.is_empty() {
        return Ok(Vec::new());
    }
    let base_rel = chunks[0].rel_offset;
    let total_pkts: usize = chunks.iter().map(|c| c.unit_count as usize).sum();
    let mut packets = Vec::with_capacity(total_pkts);

    for chunk in chunks {
        let start = (chunk.rel_offset - base_rel) as usize;
        let end = start + chunk.byte_len as usize;
        if end > slice_bytes.len() {
            return Err(CodecError::Corrupted("video GOP slice truncated".into()));
        }
        let gop = &slice_bytes[start..end];
        if gop.len() < 4 {
            return Err(CodecError::Corrupted("video GOP header truncated".into()));
        }
        let count = u32::from_le_bytes(gop[0..4].try_into().unwrap()) as usize;
        let header_bytes = 4 + count * 25;
        if gop.len() < header_bytes {
            return Err(CodecError::Corrupted(
                "video GOP packet table truncated".into(),
            ));
        }
        let mut metas = Vec::with_capacity(count);
        for i in 0..count {
            let p = 4 + i * 25;
            let pts = i64::from_le_bytes(gop[p..p + 8].try_into().unwrap());
            let dts = i64::from_le_bytes(gop[p + 8..p + 16].try_into().unwrap());
            let duration = u32::from_le_bytes(gop[p + 16..p + 20].try_into().unwrap());
            let byte_len = u32::from_le_bytes(gop[p + 20..p + 24].try_into().unwrap());
            let is_keyframe = gop[p + 24] != 0;
            metas.push(VideoPacketMeta {
                pts,
                dts,
                duration,
                byte_len,
                is_keyframe,
            });
        }
        let mut cursor = header_bytes;
        for meta in metas {
            let end_pkt = cursor + meta.byte_len as usize;
            if end_pkt > gop.len() {
                return Err(CodecError::Corrupted(
                    "video packet payload truncated".into(),
                ));
            }
            packets.push(DecodedVideoPacket {
                meta,
                data: gop[cursor..end_pkt].to_vec(),
            });
            cursor = end_pkt;
        }
    }
    Ok(packets)
}

/// Re-muxes unpacked bit-exact video packets + `VideoTrackExtra` back into a valid,
/// playable ISO/IEC 14496-12 `.mp4` file (zero re-encoding, bit-exact video bitstream).
pub fn mux_video_packets_to_mp4(
    extra: &VideoTrackExtra,
    packets: &[DecodedVideoPacket],
) -> Vec<u8> {
    fn make_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(fourcc);
        out.extend_from_slice(body);
        out
    }

    let ftyp = make_box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2avc1mp41");

    let mut mdat_body = Vec::new();
    for p in packets {
        mdat_body.extend_from_slice(&p.data);
    }
    let mdat = make_box(b"mdat", &mdat_body);
    let mdat_payload_offset = (ftyp.len() + 8) as u64;

    let timescale = extra.timescale.max(1);
    let total_dur: u64 = packets.iter().map(|p| p.meta.duration as u64).sum();

    // mvhd v0
    let mut mvhd_body = vec![0u8; 100];
    mvhd_body[12..16].copy_from_slice(&timescale.to_be_bytes());
    mvhd_body[16..20].copy_from_slice(&(total_dur.min(u32::MAX as u64) as u32).to_be_bytes());
    mvhd_body[20..24].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
    mvhd_body[24..26].copy_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
    // identity matrix at offset 36
    mvhd_body[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd_body[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd_body[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    mvhd_body[96..100].copy_from_slice(&2u32.to_be_bytes()); // next_track_id
    let mvhd = make_box(b"mvhd", &mvhd_body);

    // tkhd v0 (flags=3: enabled + in_movie)
    let mut tkhd_body = vec![0u8; 84];
    tkhd_body[3] = 3;
    tkhd_body[12..16].copy_from_slice(&1u32.to_be_bytes()); // track_id
    tkhd_body[20..24].copy_from_slice(&(total_dur.min(u32::MAX as u64) as u32).to_be_bytes());
    tkhd_body[40..44].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd_body[56..60].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd_body[72..76].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    tkhd_body[76..80].copy_from_slice(&((extra.width) << 16).to_be_bytes());
    tkhd_body[80..84].copy_from_slice(&((extra.height) << 16).to_be_bytes());
    let tkhd = make_box(b"tkhd", &tkhd_body);

    // mdhd v0
    let mut mdhd_body = vec![0u8; 24];
    mdhd_body[12..16].copy_from_slice(&timescale.to_be_bytes());
    mdhd_body[16..20].copy_from_slice(&(total_dur.min(u32::MAX as u64) as u32).to_be_bytes());
    let mdhd = make_box(b"mdhd", &mdhd_body);

    // hdlr
    let mut hdlr_body = vec![0u8; 25];
    hdlr_body[8..12].copy_from_slice(b"vide");
    let hdlr = make_box(b"hdlr", &hdlr_body);

    // vmhd + dinf/dref
    let mut vmhd_body = vec![0u8; 12];
    vmhd_body[3] = 1;
    let vmhd = make_box(b"vmhd", &vmhd_body);
    let url_box = make_box(b"url ", &[0, 0, 0, 1]);
    let mut dref_body = vec![0u8; 8];
    dref_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url_box);
    let dinf = make_box(b"dinf", &make_box(b"dref", &dref_body));

    // stsd
    let mut stsd_body = vec![0u8; 8];
    stsd_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&extra.stsd_entry);
    let stsd = make_box(b"stsd", &stsd_body);

    // stts (run-length encoded durations)
    let mut stts_runs: Vec<(u32, u32)> = Vec::new();
    for p in packets {
        if let Some(last) = stts_runs.last_mut()
            && last.1 == p.meta.duration
        {
            last.0 += 1;
        } else {
            stts_runs.push((1, p.meta.duration));
        }
    }
    let mut stts_body = vec![0u8; 8 + stts_runs.len() * 8];
    stts_body[4..8].copy_from_slice(&(stts_runs.len() as u32).to_be_bytes());
    for (i, &(cnt, dur)) in stts_runs.iter().enumerate() {
        stts_body[8 + i * 8..12 + i * 8].copy_from_slice(&cnt.to_be_bytes());
        stts_body[12 + i * 8..16 + i * 8].copy_from_slice(&dur.to_be_bytes());
    }
    let stts = make_box(b"stts", &stts_body);

    // ctts (only if any pts != dts)
    let has_ctts = packets.iter().any(|p| p.meta.pts != p.meta.dts);
    let ctts_opt = if has_ctts {
        let mut ctts_runs: Vec<(u32, i32)> = Vec::new();
        for p in packets {
            let off = (p.meta.pts - p.meta.dts) as i32;
            if let Some(last) = ctts_runs.last_mut()
                && last.1 == off
            {
                last.0 += 1;
            } else {
                ctts_runs.push((1, off));
            }
        }
        let mut body = vec![0u8; 8 + ctts_runs.len() * 8];
        body[0] = 1; // v1 signed composition offsets
        body[4..8].copy_from_slice(&(ctts_runs.len() as u32).to_be_bytes());
        for (i, &(cnt, off)) in ctts_runs.iter().enumerate() {
            body[8 + i * 8..12 + i * 8].copy_from_slice(&cnt.to_be_bytes());
            body[12 + i * 8..16 + i * 8].copy_from_slice(&off.to_be_bytes());
        }
        Some(make_box(b"ctts", &body))
    } else {
        None
    };

    // stss (keyframe sample numbers, 1-based)
    let kfs: Vec<u32> = packets
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.meta.is_keyframe.then_some((i + 1) as u32))
        .collect();
    let mut stss_body = vec![0u8; 8 + kfs.len() * 4];
    stss_body[4..8].copy_from_slice(&(kfs.len() as u32).to_be_bytes());
    for (i, &k) in kfs.iter().enumerate() {
        stss_body[8 + i * 4..12 + i * 4].copy_from_slice(&k.to_be_bytes());
    }
    let stss = make_box(b"stss", &stss_body);

    // stsc (single chunk holding all samples)
    let mut stsc_body = vec![0u8; 20];
    stsc_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc_body[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc_body[12..16].copy_from_slice(&(packets.len() as u32).to_be_bytes());
    stsc_body[16..20].copy_from_slice(&1u32.to_be_bytes());
    let stsc = make_box(b"stsc", &stsc_body);

    // stsz
    let mut stsz_body = vec![0u8; 12 + packets.len() * 4];
    stsz_body[8..12].copy_from_slice(&(packets.len() as u32).to_be_bytes());
    for (i, p) in packets.iter().enumerate() {
        stsz_body[12 + i * 4..16 + i * 4].copy_from_slice(&(p.data.len() as u32).to_be_bytes());
    }
    let stsz = make_box(b"stsz", &stsz_body);

    // co64 (64-bit safe chunk offset pointing to mdat payload)
    let mut co64_body = vec![0u8; 16];
    co64_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    co64_body[8..16].copy_from_slice(&mdat_payload_offset.to_be_bytes());
    let co64 = make_box(b"co64", &co64_body);

    let mut stbl_body = Vec::new();
    stbl_body.extend_from_slice(&stsd);
    stbl_body.extend_from_slice(&stts);
    if let Some(ctts) = ctts_opt {
        stbl_body.extend_from_slice(&ctts);
    }
    stbl_body.extend_from_slice(&stss);
    stbl_body.extend_from_slice(&stsc);
    stbl_body.extend_from_slice(&stsz);
    stbl_body.extend_from_slice(&co64);
    let stbl = make_box(b"stbl", &stbl_body);

    let mut minf_body = Vec::new();
    minf_body.extend_from_slice(&vmhd);
    minf_body.extend_from_slice(&dinf);
    minf_body.extend_from_slice(&stbl);
    let minf = make_box(b"minf", &minf_body);

    let mut mdia_body = Vec::new();
    mdia_body.extend_from_slice(&mdhd);
    mdia_body.extend_from_slice(&hdlr);
    mdia_body.extend_from_slice(&minf);
    let mdia = make_box(b"mdia", &mdia_body);

    let mut trak_body = Vec::new();
    trak_body.extend_from_slice(&tkhd);
    trak_body.extend_from_slice(&mdia);
    let trak = make_box(b"trak", &trak_body);

    let mut moov_body = Vec::new();
    moov_body.extend_from_slice(&mvhd);
    moov_body.extend_from_slice(&trak);
    let moov = make_box(b"moov", &moov_body);

    let mut out = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len());
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&mdat);
    out.extend_from_slice(&moov);
    out
}

/// **100% Bit-Exact Lossless Raw Video Frame GOP Codec** (`[T, H, W, C]` `u8` frames).
///
/// Groups frames into short independent GOPs (default 8 frames):
/// - Frame 0 (I-frame): horizontal spatial pixel delta + Zstd.
/// - Frames 1..N-1 (P-frames): bit-exact wrapping temporal delta against previous frame + Zstd.
///
/// Random temporal slices `[start_frame .. start_frame + len)` only decode the overlapping GOPs!
#[derive(Debug, Clone)]
pub struct EncodedRawVideo {
    pub payload: Vec<u8>,
    pub chunks: Vec<VarChunkEntry>,
    pub raw_blake3: [u8; 32],
}

pub fn encode_raw_video_u8_gop(
    frames_flat: &[u8],
    frame_count: u32,
    width: u32,
    height: u32,
    channels: u32,
    gop_size: u32,
    profile: CompressionProfile,
) -> Result<EncodedRawVideo> {
    let frame_bytes = (width as usize) * (height as usize) * (channels as usize);
    if frames_flat.len() != (frame_count as usize) * frame_bytes {
        return Err(CodecError::Unsupported(format!(
            "raw video length {} != {} * {}x{}x{}",
            frames_flat.len(),
            frame_count,
            width,
            height,
            channels
        )));
    }
    let raw_blake3 = *blake3::hash(frames_flat).as_bytes();
    let gop = gop_size.max(1) as usize;
    let level = match profile {
        CompressionProfile::Fast => 1,
        CompressionProfile::Balanced => 3,
        CompressionProfile::Max => 7,
    };

    let mut payload = Vec::new();
    let mut chunks = Vec::new();
    let mut delta_buf = Vec::new();

    let mut start = 0usize;
    while start < frame_count as usize {
        let count = (frame_count as usize - start).min(gop);
        delta_buf.clear();
        delta_buf.reserve(count * frame_bytes);

        // I-frame (horizontal byte-stride delta per channel)
        let f0 = &frames_flat[start * frame_bytes..(start + 1) * frame_bytes];
        let stride = channels.max(1) as usize;
        for i in 0..frame_bytes {
            let prev = if i >= stride { f0[i - stride] } else { 0 };
            delta_buf.push(f0[i].wrapping_sub(prev));
        }

        // P-frames (exact temporal delta against previous frame)
        for t in 1..count {
            let prev = &frames_flat[(start + t - 1) * frame_bytes..(start + t) * frame_bytes];
            let cur = &frames_flat[(start + t) * frame_bytes..(start + t + 1) * frame_bytes];
            for i in 0..frame_bytes {
                delta_buf.push(cur[i].wrapping_sub(prev[i]));
            }
        }

        let comp = zstd::bulk::compress(&delta_buf, level)
            .map_err(|e| CodecError::Backend(e.to_string()))?;
        let rel_offset = payload.len() as u64;
        // 1-byte flag: 1 = zstd delta, 0 = raw fallback
        if comp.len() < delta_buf.len() {
            payload.push(1);
            payload.extend_from_slice(&comp);
        } else {
            payload.push(0);
            payload.extend_from_slice(
                &frames_flat[start * frame_bytes..(start + count) * frame_bytes],
            );
        }
        let byte_len = (payload.len() as u64 - rel_offset) as u32;
        chunks.push(VarChunkEntry {
            rel_offset,
            pts_start: start as i64,
            byte_len,
            unit_start: start as u32,
            unit_count: count as u32,
            flags: CHUNK_FLAG_KEYFRAME,
        });
        start += count;
    }

    Ok(EncodedRawVideo {
        payload,
        chunks,
        raw_blake3,
    })
}

pub fn decode_raw_video_u8_slice(
    slice_bytes: &[u8],
    chunks: &[VarChunkEntry],
    width: u32,
    height: u32,
    channels: u32,
    want_start_frame: u32,
    want_frame_count: u32,
) -> Result<Vec<u8>> {
    if chunks.is_empty() || want_frame_count == 0 {
        return Ok(Vec::new());
    }
    let frame_bytes = (width as usize) * (height as usize) * (channels as usize);
    let stride = channels.max(1) as usize;
    let base_rel = chunks[0].rel_offset;
    let want_end = want_start_frame + want_frame_count;
    let mut out = Vec::with_capacity((want_frame_count as usize) * frame_bytes);

    for chunk in chunks {
        let start = (chunk.rel_offset - base_rel) as usize;
        let end = start + chunk.byte_len as usize;
        if end > slice_bytes.len() || start >= end {
            return Err(CodecError::Corrupted("raw video GOP truncated".into()));
        }
        let gop = &slice_bytes[start..end];
        let count = chunk.unit_count as usize;
        let mode = gop[0];
        let mut decoded_gop = vec![0u8; count * frame_bytes];
        if mode == 0 {
            if gop.len() - 1 != decoded_gop.len() {
                return Err(CodecError::Corrupted("raw video GOP size mismatch".into()));
            }
            decoded_gop.copy_from_slice(&gop[1..]);
        } else if mode == 1 {
            let delta = zstd::bulk::decompress(&gop[1..], count * frame_bytes)
                .map_err(|e| CodecError::Backend(e.to_string()))?;
            if delta.len() != count * frame_bytes {
                return Err(CodecError::Corrupted(
                    "raw video delta size mismatch".into(),
                ));
            }
            // Reconstruct I-frame
            for i in 0..frame_bytes {
                let prev = if i >= stride {
                    decoded_gop[i - stride]
                } else {
                    0
                };
                decoded_gop[i] = delta[i].wrapping_add(prev);
            }
            // Reconstruct P-frames
            for t in 1..count {
                let prev_off = (t - 1) * frame_bytes;
                let cur_off = t * frame_bytes;
                for i in 0..frame_bytes {
                    decoded_gop[cur_off + i] =
                        decoded_gop[prev_off + i].wrapping_add(delta[cur_off + i]);
                }
            }
        } else {
            return Err(CodecError::Corrupted(format!(
                "unknown raw video GOP mode {mode}"
            )));
        }

        // Emit only requested frames inside [want_start_frame .. want_end)
        for local_f in 0..count {
            let abs_f = chunk.unit_start + local_f as u32;
            if abs_f >= want_start_frame && abs_f < want_end {
                out.extend_from_slice(
                    &decoded_gop[local_f * frame_bytes..(local_f + 1) * frame_bytes],
                );
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Pure-Rust ISO/IEC 14496-12 (MP4/ISOBMFF) minimal lossless box parser
// ============================================================================

fn iter_boxes(mut data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        if data.len() < 8 {
            return None;
        }
        let size32 = u32::from_be_bytes(data[0..4].try_into().unwrap()) as u64;
        let fourcc: [u8; 4] = data[4..8].try_into().unwrap();
        let (hdr, total) = if size32 == 1 {
            if data.len() < 16 {
                return None;
            }
            let size64 = u64::from_be_bytes(data[8..16].try_into().unwrap());
            (16usize, size64 as usize)
        } else if size32 == 0 {
            (8usize, data.len())
        } else {
            (8usize, size32 as usize)
        };
        if total < hdr || total > data.len() {
            return None;
        }
        let body = &data[hdr..total];
        data = &data[total..];
        Some((fourcc, body))
    })
}

fn find_box<'a>(data: &'a [u8], target: &[u8; 4]) -> Option<&'a [u8]> {
    iter_boxes(data)
        .find(|(cc, _)| cc == target)
        .map(|(_, b)| b)
}

fn parse_mdhd(mdhd: &[u8]) -> Result<(u32, u64)> {
    if mdhd.len() < 24 {
        return Err(CodecError::Mp4("mdhd too short".into()));
    }
    let version = mdhd[0];
    if version == 0 {
        let timescale = u32::from_be_bytes(mdhd[12..16].try_into().unwrap());
        let duration = u32::from_be_bytes(mdhd[16..20].try_into().unwrap()) as u64;
        Ok((timescale, duration))
    } else if version == 1 && mdhd.len() >= 32 {
        let timescale = u32::from_be_bytes(mdhd[20..24].try_into().unwrap());
        let duration = u64::from_be_bytes(mdhd[24..32].try_into().unwrap());
        Ok((timescale, duration))
    } else {
        Err(CodecError::Mp4(format!(
            "unsupported mdhd version {version}"
        )))
    }
}

fn parse_stsd_video(stsd: &[u8]) -> Result<(String, u32, u32, Vec<u8>)> {
    if stsd.len() < 16 {
        return Err(CodecError::Mp4("stsd too short".into()));
    }
    let entries_data = &stsd[8..];
    let (fourcc, entry_body) = iter_boxes(entries_data)
        .next()
        .ok_or_else(|| CodecError::Mp4("stsd has no entries".into()))?;
    if entry_body.len() < 32 {
        return Err(CodecError::Mp4("visual sample entry too short".into()));
    }
    // VisualSampleEntry: 6 reserved + 2 data_ref_idx + 16 predef/reserved + 2 width + 2 height
    let width = u16::from_be_bytes(entry_body[24..26].try_into().unwrap()) as u32;
    let height = u16::from_be_bytes(entry_body[26..28].try_into().unwrap()) as u32;
    let codec_str = String::from_utf8_lossy(&fourcc).into_owned();
    Ok((codec_str, width, height, entries_data.to_vec()))
}

fn parse_stsz(stsz: &[u8]) -> Result<Vec<u32>> {
    if stsz.len() < 12 {
        return Err(CodecError::Mp4("stsz too short".into()));
    }
    let uniform_size = u32::from_be_bytes(stsz[4..8].try_into().unwrap());
    let count = u32::from_be_bytes(stsz[8..12].try_into().unwrap()) as usize;
    if uniform_size != 0 {
        return Ok(vec![uniform_size; count]);
    }
    if stsz.len() < 12 + count * 4 {
        return Err(CodecError::Mp4("stsz table truncated".into()));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = 12 + i * 4;
        out.push(u32::from_be_bytes(stsz[p..p + 4].try_into().unwrap()));
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct StscEntry {
    first_chunk: u32,
    samples_per_chunk: u32,
}

fn parse_stsc(stsc: &[u8]) -> Result<Vec<StscEntry>> {
    if stsc.len() < 8 {
        return Err(CodecError::Mp4("stsc too short".into()));
    }
    let count = u32::from_be_bytes(stsc[4..8].try_into().unwrap()) as usize;
    if stsc.len() < 8 + count * 12 {
        return Err(CodecError::Mp4("stsc truncated".into()));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = 8 + i * 12;
        out.push(StscEntry {
            first_chunk: u32::from_be_bytes(stsc[p..p + 4].try_into().unwrap()),
            samples_per_chunk: u32::from_be_bytes(stsc[p + 4..p + 8].try_into().unwrap()),
        });
    }
    Ok(out)
}

fn parse_stco(stco: &[u8]) -> Result<Vec<u64>> {
    if stco.len() < 8 {
        return Err(CodecError::Mp4("stco too short".into()));
    }
    let count = u32::from_be_bytes(stco[4..8].try_into().unwrap()) as usize;
    if stco.len() < 8 + count * 4 {
        return Err(CodecError::Mp4("stco truncated".into()));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = 8 + i * 4;
        out.push(u32::from_be_bytes(stco[p..p + 4].try_into().unwrap()) as u64);
    }
    Ok(out)
}

fn parse_co64(co64: &[u8]) -> Result<Vec<u64>> {
    if co64.len() < 8 {
        return Err(CodecError::Mp4("co64 too short".into()));
    }
    let count = u32::from_be_bytes(co64[4..8].try_into().unwrap()) as usize;
    if co64.len() < 8 + count * 8 {
        return Err(CodecError::Mp4("co64 truncated".into()));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = 8 + i * 8;
        out.push(u64::from_be_bytes(co64[p..p + 8].try_into().unwrap()));
    }
    Ok(out)
}

fn compute_sample_offsets(
    sample_sizes: &[u32],
    stsc: &[StscEntry],
    chunk_offsets: &[u64],
) -> Result<Vec<u64>> {
    let mut out = Vec::with_capacity(sample_sizes.len());
    let mut sample_idx = 0usize;
    for (ci, &chunk_off) in chunk_offsets.iter().enumerate() {
        let chunk_1based = (ci + 1) as u32;
        let mut spc = 1u32;
        for entry in stsc {
            if entry.first_chunk <= chunk_1based {
                spc = entry.samples_per_chunk;
            } else {
                break;
            }
        }
        let mut cur = chunk_off;
        for _ in 0..spc {
            if sample_idx >= sample_sizes.len() {
                break;
            }
            out.push(cur);
            cur += sample_sizes[sample_idx] as u64;
            sample_idx += 1;
        }
    }
    if out.len() != sample_sizes.len() {
        return Err(CodecError::Mp4(format!(
            "stsc/stco yielded {} samples, expected {}",
            out.len(),
            sample_sizes.len()
        )));
    }
    Ok(out)
}

fn parse_stts(stts: &[u8], num_samples: usize) -> Result<Vec<u32>> {
    if stts.len() < 8 {
        return Err(CodecError::Mp4("stts too short".into()));
    }
    let count = u32::from_be_bytes(stts[4..8].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(num_samples);
    for i in 0..count {
        let p = 8 + i * 8;
        if p + 8 > stts.len() {
            break;
        }
        let n = u32::from_be_bytes(stts[p..p + 4].try_into().unwrap()) as usize;
        let delta = u32::from_be_bytes(stts[p + 4..p + 8].try_into().unwrap());
        for _ in 0..n {
            if out.len() < num_samples {
                out.push(delta);
            }
        }
    }
    while out.len() < num_samples {
        out.push(out.last().copied().unwrap_or(1));
    }
    Ok(out)
}

fn parse_ctts(ctts: &[u8], num_samples: usize) -> Result<Vec<i64>> {
    if ctts.len() < 8 {
        return Err(CodecError::Mp4("ctts too short".into()));
    }
    let version = ctts[0];
    let count = u32::from_be_bytes(ctts[4..8].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(num_samples);
    for i in 0..count {
        let p = 8 + i * 8;
        if p + 8 > ctts.len() {
            break;
        }
        let n = u32::from_be_bytes(ctts[p..p + 4].try_into().unwrap()) as usize;
        let off = if version == 0 {
            u32::from_be_bytes(ctts[p + 4..p + 8].try_into().unwrap()) as i64
        } else {
            i32::from_be_bytes(ctts[p + 4..p + 8].try_into().unwrap()) as i64
        };
        for _ in 0..n {
            if out.len() < num_samples {
                out.push(off);
            }
        }
    }
    while out.len() < num_samples {
        out.push(0);
    }
    Ok(out)
}

fn parse_stss(stss: &[u8]) -> Result<Vec<u32>> {
    if stss.len() < 8 {
        return Err(CodecError::Mp4("stss too short".into()));
    }
    let count = u32::from_be_bytes(stss[4..8].try_into().unwrap()) as usize;
    if stss.len() < 8 + count * 4 {
        return Err(CodecError::Mp4("stss truncated".into()));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = 8 + i * 4;
        out.push(u32::from_be_bytes(stss[p..p + 4].try_into().unwrap()));
    }
    Ok(out)
}

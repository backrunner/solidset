pub mod dataset;
pub mod error;
pub mod soundex;
pub mod writer;

pub use dataset::{DatasetSummary, SolidDataset};
pub use error::{Result, SolidSetError};
pub use soundex::{
    SoundExPackOptions, UnpackStats, pack_soundex_processed, pack_video_mp4_dir,
    unpack_soundex_processed, unpack_video_mp4_dir,
};
pub use writer::{
    DatasetWriter, PreparedStream, RawVideoSpec, RecordInput, WriteStats, WriterConfig,
};

// Re-export core types so Rust consumers only need to depend on `solidset`.
pub use solidset_codec::CompressionProfile;
pub use solidset_format::{CodecId, ColumnValues, Modality, SampleDtype, Split};
pub use solidset_io::{AccessHint, IoConfig, IoMode, clone_file_cow, host_ram_bytes};
pub use solidset_pipeline::{
    AudioPairBatch, AudioPairPrefetcher, AudioPairRequest, VideoSlice, sample_quasi_random_epoch,
    sample_weighted_epoch,
};

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn end_to_end_audio_and_raw_video_roundtrip_and_prefetch() {
        let dir = tempdir().unwrap();
        let mut writer = DatasetWriter::create(dir.path(), WriterConfig::default()).unwrap();

        let n = 44100 * 3; // 3 seconds
        let clean: Vec<f32> = (0..n)
            .map(|i| (((i as f32 * 0.04).sin() * 24000.0).round() as i16) as f32 / 32768.0)
            .collect();
        let degraded: Vec<f32> = (0..n)
            .map(|i| (i as f32 * 0.04).sin() * 0.72 + (i as f32 * 0.11).cos() * 0.03)
            .collect();

        for idx in 0..4usize {
            let s_deg = PreparedStream::from_audio_f32(
                "degraded",
                &degraded,
                44100,
                1,
                8192,
                CompressionProfile::Balanced,
            )
            .unwrap();
            let s_clean = PreparedStream::from_audio_f32(
                "clean",
                &clean,
                44100,
                1,
                8192,
                CompressionProfile::Balanced,
            )
            .unwrap();
            writer
                .write_record(RecordInput {
                    record_id: format!("pair_{idx}"),
                    split: if idx < 3 {
                        Split::Train
                    } else {
                        Split::Validation
                    },
                    sampling_weight: 1.0,
                    entity_key: Some("track_a".into()),
                    entity_metadata_json: Some(br#"{"artist":"demo"}"#.to_vec()),
                    streams: vec![s_deg, s_clean],
                })
                .unwrap();
        }

        // Also add a raw lossless video record!
        let (t, w, h, c) = (16u32, 16u32, 16u32, 3u32);
        let raw_vid: Vec<u8> = (0..(t * w * h * c) as usize)
            .map(|i| ((i * 7) & 0xFF) as u8)
            .collect();
        let s_vid = PreparedStream::from_raw_video_u8(
            "video",
            &raw_vid,
            RawVideoSpec {
                frame_count: t,
                width: w,
                height: h,
                channels: c,
                fps_num: 30,
                fps_den: 1,
                gop_size: 8,
            },
            CompressionProfile::Balanced,
        )
        .unwrap();
        writer
            .write_record(RecordInput {
                record_id: "vid_0".into(),
                split: Split::Test,
                sampling_weight: 1.0,
                entity_key: None,
                entity_metadata_json: None,
                streams: vec![s_vid],
            })
            .unwrap();

        writer
            .add_column(
                "genre",
                ColumnValues::Str(vec![
                    "ambient".into(),
                    "ambient".into(),
                    "jazz".into(),
                    "jazz".into(),
                    "video".into(),
                ]),
            )
            .unwrap();

        let stats = writer.finish().unwrap();
        assert_eq!(stats.records_written, 5);
        // 3 duplicate audio pairs should be deduplicated automatically!
        assert_eq!(stats.deduplicated_streams, 6);

        let ds = SolidDataset::open_with_config(dir.path(), IoConfig::default(), true).unwrap();
        let (checked_recs, checked_streams) = ds.verify_lossless(None).unwrap();
        assert_eq!(checked_recs, 5);
        assert_eq!(checked_streams, 9);

        // Verify exact cropped prefetch batch
        let batches = vec![vec![
            AudioPairRequest {
                record_idx: 0,
                crop_start: 10_000,
                segment_length: 88_200,
                gain: 1.0,
            },
            AudioPairRequest {
                record_idx: 1,
                crop_start: 20_000,
                segment_length: 88_200,
                gain: 1.0,
            },
        ]];
        let mut pf = ds.prefetch_audio_pair_batches(batches, AccessHint::Training, 2);
        let batch = pf.next().unwrap().unwrap();
        assert_eq!(batch.batch_size, 2);
        for k in 0..88_200 {
            assert_eq!(batch.clean[k].to_bits(), clean[10_000 + k].to_bits());
            assert_eq!(batch.degraded[k].to_bits(), degraded[10_000 + k].to_bits());
            assert_eq!(
                batch.clean[88_200 + k].to_bits(),
                clean[20_000 + k].to_bits()
            );
        }

        // Verify lossless video GOP slice
        match ds
            .read_video_slice(4, "video", 5, 6, AccessHint::Training)
            .unwrap()
        {
            VideoSlice::RawU8 {
                frames,
                frame_count,
                ..
            } => {
                assert_eq!(frame_count, 6);
                let fb = (w * h * c) as usize;
                assert_eq!(frames, &raw_vid[5 * fb..11 * fb]);
            }
            _ => panic!("expected RawU8 video slice"),
        }
    }
}

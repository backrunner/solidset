pub mod error;
pub mod index_reader;
pub mod index_writer;
pub mod shard_writer;
pub mod spec;

pub use error::{FormatError, Result};
pub use index_reader::MmapIndex;
pub use index_writer::{ColumnValues, IndexBuilder};
pub use shard_writer::{ShardWriter, preallocate_file};
pub use spec::*;

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn roundtrip_shard_and_mmap_index() {
        let dir = tempdir().unwrap();
        let uuid = *blake3::hash(b"solidset-test").as_bytes()[..16]
            .first_chunk::<16>()
            .unwrap();
        let shard_path = dir.path().join("shard_0000.sset");
        let mut sw = ShardWriter::create(&shard_path, 0, uuid, Some(1024 * 1024)).unwrap();

        let rec_off = sw.begin_record().unwrap();
        assert_eq!(rec_off, SUPERBLOCK_ALIGN);
        let (s_off, s_len) = sw.write_payload(b"frame0frame1frame2").unwrap();
        let mut shard_entry = sw.finish().unwrap();

        let mut ib = IndexBuilder::new(uuid);
        shard_entry.filename_str_id = ib.intern_string("shard_0000.sset");
        ib.push_shard(shard_entry);

        let entity_idx = ib
            .intern_entity("track_1", br#"{"artist":"test","genre":"ambient"}"#)
            .unwrap();
        let entity_idx_dup = ib
            .intern_entity("track_1", br#"{"artist":"test","genre":"ambient"}"#)
            .unwrap();
        assert_eq!(entity_idx, entity_idx_dup);

        let (first_chunk, chunk_count) = ib.push_uniform_chunks(&[6, 12, 18]);
        let name_id = ib.intern_string("clean");
        let first_stream = ib.push_stream(StreamEntry {
            data_offset: s_off,
            data_len: s_len,
            total_units: 20_000,
            blake3: *blake3::hash(b"raw").as_bytes(),
            name_str_id: name_id,
            shard_id: 0,
            rate_num: 44100,
            rate_den: 1,
            dim0: 1,
            dim1: 0,
            frame_units: 8192,
            first_chunk_idx: first_chunk,
            chunk_count,
            extra_offset: 0,
            extra_len: 0,
            modality: Modality::Audio as u8,
            codec_id: CodecId::AudioF32Framed as u8,
            dtype: SampleDtype::F32 as u8,
            flags: 0,
        });
        let rec_id = ib.intern_string("row_0001");
        ib.push_record(RecordEntry {
            byte_offset: rec_off,
            record_idx: 0,
            record_id_str_id: rec_id,
            shard_id: 0,
            byte_len: s_len as u32,
            first_stream_idx: first_stream,
            entity_idx,
            sampling_weight: 0.25,
            _pad0: 0,
            stream_count: 1,
            flags: 0,
            split: Split::Train as u8,
            modality_mask: Modality::Audio.mask(),
            _pad1: [0; 2],
        });
        ib.add_column("codec_id", ColumnValues::Str(vec!["mp3-cbr-128".into()]))
            .unwrap();
        ib.add_column("cutoff_hz", ColumnValues::F64(vec![15800.5]))
            .unwrap();
        ib.add_column("held_out", ColumnValues::Bool(vec![false]))
            .unwrap();
        ib.set_dataset_meta_json(br#"{"version":1}"#.to_vec());

        let idx_path = dir.path().join("meta.sidx");
        ib.write_to_file(&idx_path).unwrap();

        let idx = MmapIndex::open(&idx_path, true).unwrap();
        assert_eq!(idx.records().len(), 1);
        assert_eq!(idx.shards().len(), 1);
        assert_eq!(idx.column_str("codec_id", 0), Some("mp3-cbr-128"));
        assert_eq!(idx.column_f64("cutoff_hz", 0), Some(15800.5));
        assert_eq!(idx.column_bool("held_out", 0), Some(false));
        assert_eq!(
            idx.read_entity_blob(0).unwrap().unwrap(),
            br#"{"artist":"test","genre":"ambient"}"#
        );
        assert_eq!(
            idx.read_dataset_meta_json().unwrap().unwrap(),
            br#"{"version":1}"#
        );

        let st = idx.find_stream(&idx.records()[0], "clean").unwrap();
        let (off, len, ff, fc, skip) = idx.plan_uniform_slice(st, 9000, 5000).unwrap();
        assert_eq!(ff, 1);
        assert_eq!(fc, 1);
        assert_eq!(skip, 9000 - 8192);
        assert_eq!(off, s_off + 6);
        assert_eq!(len, 6);
    }
}

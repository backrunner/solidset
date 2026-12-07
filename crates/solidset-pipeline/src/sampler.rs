use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use solidset_format::{MmapIndex, Split};

/// Deterministic weighted sampler with replacement (matches PyTorch `WeightedRandomSampler`).
pub fn sample_weighted_epoch(
    record_indices: &[usize],
    weights: &[f64],
    num_samples: usize,
    seed: u64,
) -> Vec<usize> {
    assert_eq!(record_indices.len(), weights.len());
    if record_indices.is_empty() || num_samples == 0 {
        return Vec::new();
    }
    let mut cdf = Vec::with_capacity(weights.len());
    let mut acc = 0.0_f64;
    for &w in weights {
        acc += w.max(0.0);
        cdf.push(acc);
    }
    if acc <= 0.0 {
        return Vec::new();
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(num_samples);
    for _ in 0..num_samples {
        let u: f64 = rng.random::<f64>() * acc;
        let pos = cdf
            .partition_point(|&c| c < u)
            .min(record_indices.len() - 1);
        out.push(record_indices[pos]);
    }
    out
}

/// FFCV-inspired **Locality-Aware Quasi-Random Superblock Sampler**.
///
/// For TB-scale datasets exceeding host RAM, pure random shuffling causes worst-case random IOPS.
/// This sampler groups records by physical `(shard_id, byte_offset / superblock_bytes)`,
/// shuffles superblocks globally per epoch, then shuffles records within a sliding window of
/// `shuffle_window` records — turning random disk seeks into sequential NVMe bursts while
/// maintaining strong statistical mixing.
pub fn sample_quasi_random_epoch(
    index: &MmapIndex,
    split: Option<Split>,
    superblock_bytes: u64,
    shuffle_window: usize,
    seed: u64,
) -> Vec<usize> {
    let sb = superblock_bytes.max(1024 * 1024);
    let mut blocks: hashbrown::HashMap<(u32, u64), Vec<usize>> = hashbrown::HashMap::new();
    for (i, rec) in index.records().iter().enumerate() {
        if let Some(sp) = split
            && rec.split != sp as u8
        {
            continue;
        }
        let key = (rec.shard_id, rec.byte_offset / sb);
        blocks.entry(key).or_default().push(i);
    }
    let mut keys: Vec<(u32, u64)> = blocks.keys().copied().collect();
    keys.sort_unstable();

    let mut rng = StdRng::seed_from_u64(seed);
    keys.shuffle(&mut rng);

    let mut flat = Vec::new();
    for k in keys {
        if let Some(mut recs) = blocks.remove(&k) {
            recs.shuffle(&mut rng);
            flat.extend(recs);
        }
    }

    // Apply sliding-window cross-superblock mixing.
    let win = shuffle_window.max(1);
    if win > 1 && flat.len() > 1 {
        for i in 0..flat.len() {
            let hi = (i + win).min(flat.len());
            let j = rng.random_range(i..hi);
            flat.swap(i, j);
        }
    }
    flat
}

use std::collections::VecDeque;
use std::sync::Arc;

use hashbrown::HashMap;
use parking_lot::Mutex;

const NUM_SHARDS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockKey {
    pub shard_id: u32,
    pub offset: u64,
    pub len: u32,
}

struct CacheShard {
    map: HashMap<BlockKey, Arc<[u8]>>,
    order: VecDeque<BlockKey>,
    used_bytes: usize,
    capacity_bytes: usize,
}

impl CacheShard {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            used_bytes: 0,
            capacity_bytes,
        }
    }

    fn get(&self, key: &BlockKey) -> Option<Arc<[u8]>> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: BlockKey, val: Arc<[u8]>) {
        if self.capacity_bytes == 0 || val.len() > self.capacity_bytes {
            return;
        }
        if self.map.contains_key(&key) {
            return;
        }
        while self.used_bytes + val.len() > self.capacity_bytes {
            if let Some(evict_key) = self.order.pop_front() {
                if let Some(removed) = self.map.remove(&evict_key) {
                    self.used_bytes = self.used_bytes.saturating_sub(removed.len());
                }
            } else {
                break;
            }
        }
        self.used_bytes += val.len();
        self.map.insert(key, val);
        self.order.push_back(key);
    }
}

/// 16-way sharded user-space compressed-block cache.
///
/// Activated when the storage backend bypasses the OS page cache (`O_DIRECT` / `F_NOCACHE`)
/// so hot compressed frames remain resident in user memory with near-zero lock contention.
pub struct CompressedBlockCache {
    shards: Vec<Mutex<CacheShard>>,
}

impl CompressedBlockCache {
    pub fn new(total_capacity_bytes: usize) -> Self {
        let per_shard = total_capacity_bytes / NUM_SHARDS;
        let shards = (0..NUM_SHARDS)
            .map(|_| Mutex::new(CacheShard::new(per_shard)))
            .collect();
        Self { shards }
    }

    #[inline]
    fn shard_for(&self, key: &BlockKey) -> &Mutex<CacheShard> {
        let h = key
            .offset
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(key.shard_id as u64);
        &self.shards[(h as usize) & (NUM_SHARDS - 1)]
    }

    pub fn get(&self, key: BlockKey) -> Option<Arc<[u8]>> {
        self.shard_for(&key).lock().get(&key)
    }

    pub fn insert(&self, key: BlockKey, bytes: &[u8]) {
        let val: Arc<[u8]> = Arc::from(bytes);
        self.shard_for(&key).lock().insert(key, val);
    }
}

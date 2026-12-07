use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crossbeam_channel::{Receiver, bounded};
use solidset_io::AccessHint;

use crate::error::Result;
use crate::reader::{AudioPairBatch, AudioPairRequest, SolidReader};

/// Asynchronous lookahead batch prefetcher that overlaps OS-native NVMe I/O + parallel SIMD
/// decoding with GPU/accelerator training steps.
///
/// While step `t` executes on MPS/CUDA, the background worker:
/// 1. Issues `advise_willneed` (`F_RDADVISE` / `POSIX_FADV_WILLNEED`) for batches `t + 2 .. t + lookahead`.
/// 2. Executes batched scatter-gather read + Rayon parallel decode for batch `t + 1`.
/// 3. Places the ready contiguous `[B, L]` batch into a bounded channel for microsecond consumption.
pub struct AudioPairPrefetcher {
    rx: Receiver<Result<AudioPairBatch>>,
    handle: Option<JoinHandle<()>>,
}

impl AudioPairPrefetcher {
    pub fn start(
        reader: Arc<SolidReader>,
        batches: Vec<Vec<AudioPairRequest>>,
        hint: AccessHint,
        prefetch_depth: usize,
    ) -> Self {
        let depth = prefetch_depth.clamp(1, 16);
        let (tx, rx) = bounded::<Result<AudioPairBatch>>(depth);

        let handle = thread::Builder::new()
            .name("solidset-prefetch".into())
            .spawn(move || {
                let lookahead = depth.min(4);
                // Seed initial OS readahead hints.
                for b in batches.iter().take(lookahead) {
                    if hint == AccessHint::Training {
                        reader.advise_audio_pair_batch(b);
                    }
                }
                for (i, batch_reqs) in batches.iter().enumerate() {
                    // Continuously issue OS readahead lookahead batches ahead of current decode.
                    if hint == AccessHint::Training
                        && let Some(future) = batches.get(i + lookahead)
                    {
                        reader.advise_audio_pair_batch(future);
                    }
                    let res = reader.read_audio_pair_batch_f32(batch_reqs, hint);
                    if tx.send(res).is_err() {
                        // Consumer dropped early (e.g., break out of epoch loop).
                        break;
                    }
                }
            })
            .expect("failed to spawn solidset-prefetch thread");

        Self {
            rx,
            handle: Some(handle),
        }
    }

    pub fn next_batch(&self) -> Option<Result<AudioPairBatch>> {
        self.rx.recv().ok()
    }
}

impl Iterator for AudioPairPrefetcher {
    type Item = Result<AudioPairBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_batch()
    }
}

impl Drop for AudioPairPrefetcher {
    fn drop(&mut self) {
        // Close receiver first by taking dummy? `rx` drops right after `Drop::drop`,
        // so join only if channel is drained or let thread exit cleanly on send err.
        if let Some(h) = self.handle.take() {
            // Note: we cannot drop `self.rx` before `h.join()`, so detach cleanly if still full.
            drop(h);
        }
    }
}

//! The ring-bus streaming state machine for the paged KV cache (Phase 2a).
//!
//! Host half of the fork's `llama_kv_stream` ring state (`achyudh/llama.cpp`, `feature/adaptive-kv-stream-rocm`,
//! `src/llama-kv-stream.h`): which attended pages stream in a ubatch, their packed ring indices, and the per-layer
//! ready/consumed flag protocol that orders the copier thread and the attention. The device ring-slot buffers, the
//! copy-engine moves over the HIP `side` stream (`Backend::copy_beside`/`beside`, `pin_host`, the `staging` ring) and
//! the copier/publisher threads land in Phase 2b/2c; this module is the scheduling brain they execute, so it is
//! unit-testable without a GPU.

use crate::kv_stream::KvStream;

/// The ring-bus state of one paged KV cache: ring assignment for the current ubatch and the per-layer flag protocol.
pub struct KvBus {
    /// Attention (KV) layers, each with its own ring slot (alternating over two device slots by layer).
    n_layers: usize,
    /// Pages each ring slot holds (streamed pages pack at the start of the slot).
    n_ring: usize,
    /// [n_pages] ring index of a page that streams in the current ubatch, -1 otherwise.
    page_ring: Vec<i32>,
    /// Pages streamed in the current ubatch.
    n_streamed: usize,
    /// [n_layers] the layer's ring-slot copies have landed (the publisher sets it).
    ready: Vec<bool>,
    /// [n_layers] the attention has released the layer's ring slot (the copier may refill it again).
    consumed: Vec<bool>,
}

impl KvBus {
    /// New ring-bus state for `n_pages` logical pages, `n_layers` KV layers and `n_ring` pages a ring slot holds.
    pub fn new(n_pages: usize, n_layers: usize, n_ring: usize) -> Self {
        Self {
            n_layers,
            n_ring,
            page_ring: vec![-1i32; n_pages],
            n_streamed: 0,
            ready: vec![false; n_layers],
            consumed: vec![false; n_layers],
        }
    }

    /// The attended pages that are not resident in `pool`: these stream in this ubatch (the fork's "attended pages
    /// that are not resident stream in every ubatch"). Distinct, in first-attended order. A `seen` bitmap of
    /// `n_pages` keeps the distinct check O(1) per page; an `out.contains` scan was O(n_streamed^2) when most of a
    /// large context is non-resident.
    pub fn stream_pages(&self, pool: &KvStream, attended: &[usize]) -> Vec<usize> {
        let mut seen = vec![false; pool.n_pages()];
        let mut out: Vec<usize> = Vec::new();
        for &cell in attended {
            let page = pool.page_of(cell);
            if !pool.is_resident(page) && !seen[page] {
                seen[page] = true;
                out.push(page);
            }
        }
        out
    }

    /// Assign packed ring indices to `stream` pages (the fork packs streamed pages at the start of the slot) and
    /// record them in `page_ring`. Returns `(page, ring)` pairs in stream order ‒ the copy jobs a Phase 2b executor
    /// runs per layer (host store page ‑ ring-slot page). Errors when more pages need to stream than the ring slot
    /// holds (`n_ring`): the indices would overflow the slot and Phase 2b would write out of bounds. The state is
    /// left untouched on that error.
    pub fn assign_ring(&mut self, stream: &[usize]) -> anyhow::Result<Vec<(usize, usize)>> {
        anyhow::ensure!(stream.len() <= self.n_ring,
            "ring slot holds {} pages but {} need to stream: raise the decode resident budget", self.n_ring, stream.len());
        for p in 0..self.page_ring.len() { self.page_ring[p] = -1; }
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (i, &page) in stream.iter().enumerate() {
            self.page_ring[page] = i as i32;
            out.push((page, i));
        }
        self.n_streamed = stream.len();
        Ok(out)
    }

    /// Whether the current ubatch streams any page (the attention must wait for the copy engine).
    pub fn synced(&self) -> bool { self.n_streamed > 0 }

    /// The ring index a page streams at in the current ubatch, -1 if it does not stream.
    pub fn ring_of(&self, page: usize) -> i32 { self.page_ring[page] }

    /// Pages each ring slot holds.
    pub fn n_ring(&self) -> usize { self.n_ring }

    /// Mark a layer's ring-slot copies as landed (the publisher thread sets this when the copy engine finishes).
    pub fn set_ready(&mut self, layer: usize) { self.ready[layer] = true; }
    /// Mark a layer's ring slot as released by the attention (the copier may refill it for a later ubatch).
    pub fn set_consumed(&mut self, layer: usize) { self.consumed[layer] = true; }
    /// Whether a layer's ring slot has landed copies the attention can read.
    pub fn is_ready(&self, layer: usize) -> bool { self.ready[layer] }
    /// Whether a layer's ring slot is released (free for the copier to refill).
    pub fn is_consumed(&self, layer: usize) -> bool { self.consumed[layer] }

    /// Forget the ring state (the cache was cleared): no page streams, every layer's slot is free.
    pub fn clear(&mut self) {
        for p in 0..self.page_ring.len() { self.page_ring[p] = -1; }
        self.n_streamed = 0;
        for l in 0..self.n_layers { self.ready[l] = false; self.consumed[l] = false; }
    }
}

/// Whether two ubatches stream exactly the same `(page, ring)` copies. A prefetch is only valid when the next
/// ubatch streams what was prefetched (the fork publishes a prefetch "only when the next ubatch streams exactly
/// the same copies"); otherwise the prefetched data is copied over again.
pub fn prefetch_matches(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x == y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_stream::{KvStream, PAGE_SIZE};

    #[test]
    fn stream_pages_finds_the_non_resident() {
        // pool: 4 pages, 2 slots. Make pages 0 and 1 resident.
        let mut pool = KvStream::new(PAGE_SIZE, 4, 2, 0, 128);
        pool.prepare(&[0]);
        pool.prepare(&[PAGE_SIZE]);
        let bus = KvBus::new(4, 1, 8);
        // attend pages 0 (resident), 2 (not), 3 (not), 2 again (distinct)
        let stream = bus.stream_pages(&pool, &[0, 2 * PAGE_SIZE, 3 * PAGE_SIZE, 2 * PAGE_SIZE]);
        assert_eq!(stream.len(), 2);
        assert_eq!(stream[0], 2);
        assert_eq!(stream[1], 3);
    }

    #[test]
    fn assign_ring_packs_indices() {
        let mut bus = KvBus::new(6, 2, 8);
        assert!(!bus.synced());
        let jobs = bus.assign_ring(&[1, 3, 5]).unwrap();
        assert_eq!(jobs.len(), 3);
        assert!(bus.synced());
        assert_eq!(bus.ring_of(1), 0);
        assert_eq!(bus.ring_of(3), 1);
        assert_eq!(bus.ring_of(5), 2);
        assert_eq!(bus.ring_of(0), -1); // not streamed
    }

    #[test]
    fn assign_ring_clears_the_previous() {
        let mut bus = KvBus::new(4, 1, 8);
        bus.assign_ring(&[1, 2]).unwrap();
        let jobs = bus.assign_ring(&[0]).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(bus.ring_of(1), -1);
        assert_eq!(bus.ring_of(2), -1);
        assert_eq!(bus.ring_of(0), 0);
    }

    #[test]
    fn assign_ring_rejects_more_than_the_slot_holds() {
        // ring slot holds 2 pages; 3 need to stream: must reject, not overflow the slot.
        let mut bus = KvBus::new(6, 1, 2);
        let r = bus.assign_ring(&[1, 3, 5]);
        assert!(r.is_err());
        // the state is left untouched on rejection
        assert!(!bus.synced());
        assert_eq!(bus.ring_of(1), -1);
        assert_eq!(bus.ring_of(3), -1);
    }

    #[test]
    fn prefetch_matches_only_identical_streams() {
        let a = [(1usize, 0), (3, 1)];
        let b = [(1usize, 0), (3, 1)];
        let c = [(1usize, 0), (4, 1)];
        let d = [(1usize, 0)];
        assert!(prefetch_matches(&a, &b));
        assert!(!prefetch_matches(&a, &c));
        assert!(!prefetch_matches(&a, &d));
    }

    #[test]
    fn ready_consumed_flags_per_layer() {
        let mut bus = KvBus::new(4, 3, 8);
        assert!(!bus.is_ready(0));
        assert!(!bus.is_consumed(0));
        bus.set_ready(1);
        assert!(bus.is_ready(1));
        assert!(!bus.is_ready(0));
        bus.set_consumed(2);
        assert!(bus.is_consumed(2));
        assert!(!bus.is_consumed(0));
    }

    #[test]
    fn clear_resets_the_ring() {
        let mut bus = KvBus::new(4, 2, 8);
        bus.assign_ring(&[1, 2]).unwrap();
        bus.set_ready(0);
        bus.set_consumed(1);
        bus.clear();
        assert!(!bus.synced());
        assert_eq!(bus.ring_of(1), -1);
        assert!(!bus.is_ready(0));
        assert!(!bus.is_consumed(1));
    }
}
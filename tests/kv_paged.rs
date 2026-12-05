//! The paged KV decode kernel's pointer math on Vulkan, with no threads, no DMA and no ring bus: the pool slot and
//! the ring slot are filled by hand with known q8 patterns (every value of page 0 decodes to 1.0, of page 1 to 2.0),
//! the page table is hand-built (page 0 resident at pool slot 0, page 1 streamed at ring page 0), a trivial all-ones
//! query runs, and the partials are checked to weigh each page's K/V at the right address. ROCm is buggy for now (the
//! HIP path is blocked until its PR lands), so this verifies the shader's page-table addressing on Vulkan. The data is
//! already in the right place; this asks only does the shader read it correctly. A page read from the wrong address
//! would shift the softmax weights by O(1), far past the tolerance, so this pins the addressing.
mod common;
use common::{down, up};
use rusting_strata::backend::Backend;

#[test]
fn ink_attn_paged_reads_pool_and_ring_by_page_table() {
    // Force the q8 compile the paged cache targets; Vk::new reads the mode once at creation, so clean the env up after.
    unsafe { std::env::set_var("STRATA_KV_K", "q8"); std::env::set_var("STRATA_KV_V", "q8"); }
    let vk = match common::vk_new() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; }
    };
    unsafe { std::env::remove_var("STRATA_KV_K"); std::env::remove_var("STRATA_KV_V"); }
    let g: &dyn Backend = &vk;

    // A tiny paged cache: 2 pages of page_size 4, nkv 1, hd 64, one query head at position 7 (so rows = pos + 1 = 8
    // keys). Page 0 is resident at pool slot 0, page 1 streams at ring page 0.
    let (page_size, nkv, hd, rows, nh, pos) = (4usize, 1usize, 64usize, 8usize, 1usize, 7usize);
    let (nr, ext) = (0usize, 0usize);
    let k_row = hd + hd / 16;   // q8 row: hd i8 bytes + hd/32 f16 block scales = 68 bytes at hd 64
    let v_row = k_row;
    let (n_pool, n_ring) = (1usize, 1usize);
    let chunks = rows.div_ceil(64);

    // The q8 row of a constant decoded value: hd i8 bytes of `iv`, then hd/32 block scales of f16 1.0 (bits 0x3C00,
    // little-endian bytes 0x00 0x3C), so every value decodes to rh(iv * 1.0) = iv exactly.
    let mut row_1: Vec<u8> = vec![1u8; hd];
    let mut row_2: Vec<u8> = vec![2u8; hd];
    for _ in 0..hd / 32 {
        row_1.push(0x00); row_1.push(0x3C);
        row_2.push(0x00); row_2.push(0x3C);
    }
    assert_eq!(row_1.len(), k_row);

    // Pool slot 0 holds the physical rows of logical positions 0..page_size; ring page 0 those of page_size..2*page_size.
    let (n_rows_pool, n_rows_ring) = (n_pool * page_size * nkv, n_ring * page_size * nkv);
    let pool_k_host: Vec<u8> = (0..n_rows_pool).flat_map(|_| row_1.iter().map(|x| *x)).collect();
    let ring_k_host: Vec<u8> = (0..n_rows_ring).flat_map(|_| row_2.iter().map(|x| *x)).collect();
    let pool_v_host: Vec<u8> = (0..n_rows_pool).flat_map(|_| row_1.iter().map(|x| *x)).collect();
    let ring_v_host: Vec<u8> = (0..n_rows_ring).flat_map(|_| row_2.iter().map(|x| *x)).collect();
    // page 0 -> pool slot 0 (>= 0 resident); page 1 -> ring page 0, encoded -1 - 0 = -1 (streamed).
    let table_host: Vec<i32> = [0i32, -1i32].iter().map(|x| *x).collect();
    let q_host: Vec<f32> = (0..nh * hd).map(|_| 1.0f32).collect();
    let sink_host: Vec<f32> = vec![0.0f32; nh];
    let r_host: Vec<f32> = vec![0.0f32; 4];   // dummies: nr = 0 and ext = 0, so neither is read
    let bias_host: Vec<f32> = vec![0.0f32; 4];

    let (pool_k, pool_v, ring_k, ring_v) = (up(g, &pool_k_host), up(g, &pool_v_host), up(g, &ring_k_host), up(g, &ring_v_host));
    let (table, qb, sinkb, rb, biasb) = (up(g, &table_host), up(g, &q_host), up(g, &sink_host), up(g, &r_host), up(g, &bias_host));
    let sc = g.zeros::<f32>(nh * chunks * (hd + 2)).unwrap();

    g.ink_attn_paged(qb.addr(), rb.addr(), sinkb.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(),
                     ring_v.addr(), table.addr(), biasb.addr(), sc.addr(), rows, pos, nh, nkv, hd, nr, ext,
                     page_size, k_row, v_row).unwrap();
    g.sync().unwrap();
    let got = down::<f32>(g, &sc);

    // The reference, from the hand-built layout (not the kernel's formula): key i's K is 1.0 for i < page_size and
    // 2.0 after, its V the same, q is all ones, so the logit is hd * kval / sqrt(hd) = 8 * kval and the partial is
    // the softmax-weighted V sum. page 0 and page 1 each hold page_size keys.
    let scale = 1.0f32 / (hd as f32).sqrt();
    let scores: Vec<f32> = (0..rows).map(|i| {
        let kval = if i < page_size { 1.0f32 } else { 2.0f32 };
        (hd as f32) * kval * scale
    }).collect();
    let mx = scores.iter().fold(-3.0e38f32, |a, b| f32::max(a, *b));
    let ps: Vec<f32> = scores.iter().map(|x| (*x - mx).exp()).collect();
    let z: f32 = ps.iter().sum();
    let w0: f32 = (0..page_size).map(|i| ps[i]).sum();
    let w1: f32 = (page_size..rows).map(|i| ps[i]).sum();
    let wsum = w0 * 1.0f32 + w1 * 2.0f32;
    let want: Vec<f32> = (0..hd + 2).map(|i| if i == 0 { mx } else if i == 1 { z } else { wsum }).collect();

    let worst = got.iter().zip(want.iter()).map(|(a, b)| (*a - *b).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-3,
        "paged partials off by {worst} (mx {mx}, z {z}, wsum {wsum}): got {:?}, want {:?}", &got, &want);
}
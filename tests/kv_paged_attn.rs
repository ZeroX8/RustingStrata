//! The gpu_model paged KV kernels' pointer math on Vulkan (Stage A of the paged port): the paged `kv_store_paged`
//! writes the same bytes the contiguous `kv_store` writes at the table-resolved pool rows, and the paged decode /
//! prefill attention reads them bit-identically to the contiguous kernels over the same values. qwen4exp runs through
//! the gpu_model path (not inkling2), so these kernels are its paged decode/prefill/store; the addressing mirrors
//! `ink_attn_paged`'s (pool slot >= 0, streamed ring slot -1 - ring, the i32::MIN guard in `kv_resolve`). Small buffers
//! + a tiny GQA shape, since Ember uses ~12GB of the only GPU. q8 K / q8 V (the paged cache's target mode) in the first
//! three; one f16 test covers the UV4/WIDE load paths at the model's head_dim 256.
mod common;
use common::{down, up};
use rusting_strata::backend::{Backend, ATT_SPLITS};

/// Vk::new with the KV mode forced through the env (`Some(("q8", "q8"))`) or left at the default (f16), serialized
/// around creation like the kv_paged/kv_runtime tests (the env race they hit; see memory #100).
fn vk_for_q8() -> anyhow::Result<rusting_strata::vulkan::Vk> {
    unsafe { std::env::set_var("STRATA_KV_K", "q8"); std::env::set_var("STRATA_KV_V", "q8"); }
    let vk = common::vk_new();
    unsafe { std::env::remove_var("STRATA_KV_K"); std::env::remove_var("STRATA_KV_V"); }
    vk
}

/// The q8 row of a constant decoded value: hd i8 bytes of `iv`, then hd/32 f16 1.0 scales (0x00 0x3C), so every value
/// decodes to rh(iv * 1.0) = iv exactly (the kv_paged tests' rows).
fn q8_row(iv: u8, hd: usize) -> Vec<u8> {
    let mut row = vec![iv; hd];
    for _ in 0..hd / 32 { row.push(0x00); row.push(0x3C); }
    row
}

/// Bit-exact compare of two f32 outputs (the paged change is addressing only, so the arithmetic must not move),
/// reporting how many values differ and the worst difference.
fn assert_same(tag: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{tag}: lengths differ");
    let mut worst = 0.0f32;
    let mut n_bad = 0;
    for (a, b) in got.iter().zip(want.iter()) {
        if a.to_bits() != b.to_bits() {
            n_bad += 1;
            worst = worst.max((a - b).abs());
        }
    }
    let got_len = got.len();
    assert_eq!(n_bad, 0, "{tag}: {n_bad} of {got_len} values differ (worst {worst}); got {:?}, want {:?}",
        &got[..got.len().min(6)], &want[..want.len().min(6)]);
}

#[test]
fn kv_store_paged_writes_the_rows_contiguous_store_writes() {
    // The store's page-table addressing: 4 tokens at positions 0..4 (page 0), the table placing page 0 at pool slot 1,
    // so the pool's physical rows are slot 1's (phys = 1 * page_size + cell). The contiguous store at the same positions
    // must land the identical bytes (same kv_put, same mode) at rows 0..4. q8, serialized around Vk::new.
    let _gpu = common::gpu_lock();
    let vk = match vk_for_q8() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; }
    };
    let g: &dyn Backend = &vk;

    let (hd, nkv, page_size, n_pages, t) = (64usize, 1usize, 4usize, 2usize, 4usize);
    let (n, n_kv) = (nkv * hd, n_pages * page_size);
    let k_row = hd + hd / 16;   // q8 row at nkv 1: hd i8 + hd/32 f16 scales = 68 bytes per position
    // Distinct k/v values per cell, so a wrong physical row lands different bytes.
    let k_host: Vec<f32> = (0..t * n).map(|i| (i as f32) * 0.125 - 1.0).collect();
    let v_host: Vec<f32> = (0..t * n).map(|i| -(i as f32) * 0.0625).collect();
    let (kb, vb, stepb) = (up(g, &k_host), up(g, &v_host), up(g, &[0i32]));

    // The contiguous cache (n_kv positions of n values, q8) and the 2-slot pool.
    let (kc, vc) = (g.zeros::<u8>(n_kv * k_row).unwrap(), g.zeros::<u8>(n_kv * k_row).unwrap());
    let (pool_k, pool_v) = (g.zeros::<u8>(2 * page_size * k_row).unwrap(), g.zeros::<u8>(2 * page_size * k_row).unwrap());
    let tableb = up(g, &[1i32, -1i32]);   // page 0 resident at pool slot 1; page 1 streamed (never written here)

    g.kv_store(kb.addr(), vb.addr(), kc.addr(), vc.addr(), n, t, stepb.addr(), hd).unwrap();
    g.kv_store_paged(kb.addr(), vb.addr(), pool_k.addr(), pool_v.addr(), tableb.addr(), n, t, stepb.addr(), hd, page_size).unwrap();
    g.sync().unwrap();

    // Pool slot 1's rows (phys = page_size + cell) are the contiguous cache's positions 0..t, K and V.
    let (got_k, want_k) = (down::<u8>(g, &pool_k), down::<u8>(g, &kc));
    let (got_v, want_v) = (down::<u8>(g, &pool_v), down::<u8>(g, &vc));
    for r in 0..t {
        assert_eq!(&got_k[(page_size + r) * k_row..(page_size + r + 1) * k_row], &want_k[r * k_row..(r + 1) * k_row],
            "K row {r}: the paged store's pool row differs from the contiguous store's");
        assert_eq!(&got_v[(page_size + r) * k_row..(page_size + r + 1) * k_row], &want_v[r * k_row..(r + 1) * k_row],
            "V row {r}: the paged store's pool row differs from the contiguous store's");
    }
}

#[test]
fn attn_decode_q_paged_matches_contiguous_decode_q8() {
    // The decode's page-table addressing at both quantized load widths: hd 64 (ldkv2 word-pair loads) and hd 128
    // (ldkv4 uvec2 loads), one query token at position 7 over the 2-page (8-cell) context, page 0 resident at pool
    // slot 0 (values 1.0), page 1 streamed at ring page 0 (values 2.0). Both gq regimes (gq_min 0: the GQA entry;
    // i32::MAX: the G = 1 entry). The paged output must be bit-identical to the contiguous one over the same values.
    let _gpu = common::gpu_lock();
    let vk = match vk_for_q8() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; }
    };
    let g: &dyn Backend = &vk;

    let (nkv, nh, page_size, n_pages, nt, pos) = (1usize, 2usize, 4usize, 2usize, 1usize, 7usize);
    let n_kv = n_pages * page_size;   // 8
    for hd in [64usize, 128usize] {
        let k_row = hd + hd / 16;
        let scale = 1.0f32 / (hd as f32).sqrt();
        // The hand-built caches: positions 0..4 decode to 1.0 (pool page 0), 4..8 to 2.0 (ring page 0).
        let row_1 = q8_row(1, hd);
        let row_2 = q8_row(2, hd);
        assert_eq!(row_1.len(), k_row);
        let cache_host: Vec<u8> = (0..n_kv).flat_map(|p| if p < page_size { row_1.iter() } else { row_2.iter() }.map(|x| *x)).collect();
        let pool_host: Vec<u8> = (0..page_size).flat_map(|_| row_1.iter().map(|x| *x)).collect();   // pool slot 0: page 0
        let ring_host: Vec<u8> = (0..page_size).flat_map(|_| row_2.iter().map(|x| *x)).collect();   // ring page 0: page 1
        let table_host = [0i32, -1i32];
        let q_host: Vec<f32> = (0..nt * nh * hd).map(|_| 1.0f32).collect();
        let step_host: Vec<i32> = vec![pos as i32, 0];

        let (kc, vc) = (up(g, &cache_host), up(g, &cache_host));
        let (pool_k, pool_v, ring_k, ring_v, tableb) =
            (up(g, &pool_host), up(g, &pool_host), up(g, &ring_host), up(g, &ring_host), up(g, &table_host));
        let (qb, stepb) = (up(g, &q_host), up(g, &step_host));
        let part_sz = nt * nh * ATT_SPLITS * (hd + 2);
        let (part_c, part_p) = (g.zeros::<f32>(part_sz).unwrap(), g.zeros::<f32>(part_sz).unwrap());
        let (out_c, out_p) = (g.zeros::<f32>(nt * nh * hd).unwrap(), g.zeros::<f32>(nt * nh * hd).unwrap());

        for gq_min in [0i32, i32::MAX] {
            g.attn_decode_q(qb.addr(), kc.addr(), vc.addr(), 0, out_c.addr(), part_c.addr(), stepb.addr(),
                nh, nkv, hd, scale, gq_min, nt, 0, 0, 0, 0, 0).unwrap();
            g.attn_decode_q_paged(qb.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(), ring_v.addr(), tableb.addr(),
                0, out_p.addr(), part_p.addr(), stepb.addr(), nh, nkv, hd, scale, gq_min, nt, page_size, 0, 0, 0, 0, 0).unwrap();
            g.sync().unwrap();
            assert_same(&format!("decode hd {hd} gq_min {gq_min}"), &down::<f32>(g, &out_p), &down::<f32>(g, &out_c));
            g.put(&vec![0.0f32; nt * nh * hd], &out_c, 0).unwrap();
            g.put(&vec![0.0f32; nt * nh * hd], &out_p, 0).unwrap();
        }
    }
}

#[test]
fn attn_prefill_m_paged_matches_contiguous_prefill_q8() {
    // The prefill's page-table addressing: 8 causal query tokens at positions 0..8 over the 2-page context (the last
    // token's keys span both pages), page 0 resident at pool slot 0 (1.0), page 1 streamed at ring page 0 (2.0).
    // The paged output must be bit-identical to the contiguous one (the coop or dp kernel, whichever the device runs).
    let _gpu = common::gpu_lock();
    let vk = match vk_for_q8() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; }
    };
    let g: &dyn Backend = &vk;

    let (hd, nkv, nh, page_size, n_pages, nt) = (64usize, 1usize, 2usize, 4usize, 2usize, 8usize);
    let n_kv = n_pages * page_size;   // 8
    let k_row = hd + hd / 16;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let row_1 = q8_row(1, hd);
    let row_2 = q8_row(2, hd);
    assert_eq!(row_1.len(), k_row);
    let cache_host: Vec<u8> = (0..n_kv).flat_map(|p| if p < page_size { row_1.iter() } else { row_2.iter() }.map(|x| *x)).collect();
    let pool_host: Vec<u8> = (0..page_size).flat_map(|_| row_1.iter().map(|x| *x)).collect();
    let ring_host: Vec<u8> = (0..page_size).flat_map(|_| row_2.iter().map(|x| *x)).collect();
    let table_host = [0i32, -1i32];
    let q_host: Vec<f32> = (0..nt * nh * hd).map(|_| 1.0f32).collect();
    let step_host = [0i32];

    let (kc, vc) = (up(g, &cache_host), up(g, &cache_host));
    let (pool_k, pool_v, ring_k, ring_v, tableb) =
        (up(g, &pool_host), up(g, &pool_host), up(g, &ring_host), up(g, &ring_host), up(g, &table_host));
    let (qb, stepb) = (up(g, &q_host), up(g, &step_host));
    let (out_c, out_p) = (g.zeros::<f32>(nt * nh * hd).unwrap(), g.zeros::<f32>(nt * nh * hd).unwrap());

    g.attn_prefill_m(qb.addr(), kc.addr(), vc.addr(), 0, out_c.addr(), stepb.addr(), nt, nh, nkv, hd, scale, 0, 0, 0, 0).unwrap();
    g.attn_prefill_m_paged(qb.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(), ring_v.addr(), tableb.addr(),
        0, out_p.addr(), stepb.addr(), nt, nh, nkv, hd, scale, page_size, 0, 0, 0, 0).unwrap();
    g.sync().unwrap();
    assert_same("prefill q8", &down::<f32>(g, &out_p), &down::<f32>(g, &out_c));
}

#[test]
fn paged_attention_matches_contiguous_f16() {
    // The f16 (mode 0) load paths at the model's head_dim: the decode's WIDE uvec4 loads (nt >= 2, PER % 8 == 0 at
    // hd 256) and the prefill's UV4 tile loads. Same 2-page layout (pool 1.0, ring 2.0) in f16 bits (0x3C00, 0x4000).
    let _gpu = common::gpu_lock();
    let vk = match common::vk_new() {   // no STRATA_KV_*: the default f16 cache
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; }
    };
    let g: &dyn Backend = &vk;

    let (hd, nkv, nh, page_size, n_pages) = (256usize, 1usize, 2usize, 4usize, 2usize);
    let n_kv = n_pages * page_size;   // 8
    let row_1 = vec![0x3C00u16; hd];   // f16 1.0
    let row_2 = vec![0x4000u16; hd];   // f16 2.0
    let cache_host: Vec<u16> = (0..n_kv).flat_map(|p| if p < page_size { row_1.iter() } else { row_2.iter() }.map(|x| *x)).collect();
    let pool_host: Vec<u16> = (0..page_size).flat_map(|_| row_1.iter().map(|x| *x)).collect();
    let ring_host: Vec<u16> = (0..page_size).flat_map(|_| row_2.iter().map(|x| *x)).collect();
    let table_host = [0i32, -1i32];
    let (kc, vc) = (up(g, &cache_host), up(g, &cache_host));
    let (pool_k, pool_v, ring_k, ring_v, tableb) =
        (up(g, &pool_host), up(g, &pool_host), up(g, &ring_host), up(g, &ring_host), up(g, &table_host));

    // Decode: 2 tokens (the WIDE path) at positions 6 and 7.
    let (nt_d, scale_d) = (2usize, 1.0f32 / (hd as f32).sqrt());
    let q_d: Vec<f32> = (0..nt_d * nh * hd).map(|_| 1.0f32).collect();
    let step_d = up(g, &[6i32, 7i32]);
    let qb_d = up(g, &q_d);
    let part_sz = nt_d * nh * ATT_SPLITS * (hd + 2);
    let (part_c, part_p) = (g.zeros::<f32>(part_sz).unwrap(), g.zeros::<f32>(part_sz).unwrap());
    let (out_c, out_p) = (g.zeros::<f32>(nt_d * nh * hd).unwrap(), g.zeros::<f32>(nt_d * nh * hd).unwrap());
    g.attn_decode_q(qb_d.addr(), kc.addr(), vc.addr(), 0, out_c.addr(), part_c.addr(), step_d.addr(),
        nh, nkv, hd, scale_d, 0, nt_d, 0, 0, 0, 0, 0).unwrap();
    g.attn_decode_q_paged(qb_d.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(), ring_v.addr(), tableb.addr(),
        0, out_p.addr(), part_p.addr(), step_d.addr(), nh, nkv, hd, scale_d, 0, nt_d, page_size, 0, 0, 0, 0, 0).unwrap();
    g.sync().unwrap();
    assert_same("decode f16 WIDE", &down::<f32>(g, &out_p), &down::<f32>(g, &out_c));

    // Prefill: 8 causal tokens at positions 0..8.
    let nt_p = 8usize;
    let q_p: Vec<f32> = (0..nt_p * nh * hd).map(|_| 1.0f32).collect();
    let step_p = up(g, &[0i32]);
    let qb_p = up(g, &q_p);
    let (outc2, outp2) = (g.zeros::<f32>(nt_p * nh * hd).unwrap(), g.zeros::<f32>(nt_p * nh * hd).unwrap());
    g.attn_prefill_m(qb_p.addr(), kc.addr(), vc.addr(), 0, outc2.addr(), step_p.addr(), nt_p, nh, nkv, hd, scale_d, 0, 0, 0, 0).unwrap();
    g.attn_prefill_m_paged(qb_p.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(), ring_v.addr(), tableb.addr(),
        0, outp2.addr(), step_p.addr(), nt_p, nh, nkv, hd, scale_d, page_size, 0, 0, 0, 0).unwrap();
    g.sync().unwrap();
    assert_same("prefill f16", &down::<f32>(g, &outp2), &down::<f32>(g, &outc2));
}
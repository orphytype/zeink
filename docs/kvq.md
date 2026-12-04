# KVQ: two-tier KV cache for `zeink`

Native port of the `--kvq` design from **JetBrains Hardware's llama.cpp**
(`inkling2-mini-500k` branch, `docs/development/kvq-algorithm.md`,
`src/llama-kvq-{codec,pack,fit,pool,store}.cpp`,
`ggml/src/ggml-cuda/kvq-{attn,fit}.cu`).

Original design and implementation: **Stanislav Erokhin** and
**Vladimir Sotnikov** at JetBrains, MIT License. The Zig codec in
`src/kvq.zig` follows their transform, water-filling and packing rules.

Status: **Phase B1/B2 kernels**. The codec, the 8K chunk fitter, the
memory-budget model, the paged host tier, the `KvqCache` chunk store, and
three SG16 kernels (`kvq_coarse_attn_sg16`, `kvq_q8_attn_sg16`,
`kvq_attn_fused_sg16`) are implemented and tested. The coarse kernel
matches its packed CPU reference at 1.5e-7, the Q8_0 kernel matches direct
attention at 1.2e-7, and the fused multi-chunk + Q8-tail kernel matches a
direct reference at 4.7e-3 (the residual is int8 table quantization).
The kernels are scalar SG16 versions. A zero-barrier fast path
(`kvq_fast_part_sg16` + `kvq_lse_merge_sg16`) removes the per-row
`wg_sum16`/SLM barrier: it matches the fused kernel at 1.49e-7 and has
`spill_size = 0`. On the Arc B580, 8 KV heads x 500,000 packed rows take
**~824 ms per Global visit** (~6.6 s for all 8), against a ~3.5 ms
bandwidth floor: the remaining cost is scalar per-component unpacking and
arithmetic, not memory bandwidth. The engine graph integration, the
resident/prefetch worker and the 500K end-to-end qualification remain.
`--kvq` is accepted by the CLI but refuses to run until that integration
is qualified (`--kv6` remains the default).

## 1. What the codec actually is

It is **not** a base-3 or vector-codebook "1.5-bit" format. It is a
per-chunk, metric-weighted KLT with integer bit allocation, K2V1:

- 8,192 rows per chunk. One table per `(layer, kv head, K|V)` and chunk.
- For a chunk, let `x` be the rows and `M` the error metric:
  - K: `M_K = sum_t q_t q_t^T` (the chunk's query Gram).
  - V: `M_V = sum_r D_r (W_o,r^T W_o,r) D_r`, where `D_r` is the diagonal
    of the chunk's mean `sigmoid(gate)` for query head `r`.
- Whiten by `M = L L^T` (Cholesky with a ridge), then diagonalize
  `L^T Sigma L = U Lambda U^T`. The forward/inverse transforms are
  `F = L U`, `F^-1 = U^T L^-1`. In `y = (x - mu) F` the Euclidean error
  equals the `M`-weighted error in `x`.
- Reverse water-filling gives each of the `D` components
  `b_c in [0, 8]`, with `sum b_c = round(avg_bits * D)`:
  `avg_bits = 2` for K, `1` for V. Low-variance components get zero bits
  (they are represented by `mu`); high-energy directions get 3-5 bits.
- Each active component uses a uniform mid-rise quantizer with
  `step[c] = gauss_step[b_c] * sigma[c]` (Gaussian-optimal steps).
- V rows are split into a per-token gain and a normalized shape only for
  models that do not RMS-normalize V. Inkling-2-Mini RMS-normalizes V,
  so `GGML_KVQ_NO_VGAIN` drops the gain word (4 B/row).
- Codes are bit-packed in packed order: components sorted by bits
  descending, then component index. A K row is 8 u32 words, a V row 4
  (D = 128, K 2 bits, V 1 bit). The device table slot is
  `int8 inv[D*D]` with one scale per component, followed by
  `aux = [step*scale (D), mu (D), bits (D)]` floats.

The fit is deterministic and per-chunk: a chunk's tables depend only on
its own Q8_0 rows and statistics, so truncation, rollback and prefix
sharing are exact.

## 2. Two tiers

| Tier | Where | Contents |
|---|---|---|
| Coarse | GDDR6 | K2V1 codes + per-chunk tables for every fitted row |
| Precise store | pinned host RAM | exact Q8_0 K/V rows of the same positions |
| Resident | GDDR6 | 4 sinks + `resident_cap` exact Q8_0 rows per `(layer, kv head)` + 1 trash slot |
| Ring/tail | pinned host + rotating device buffers | rows after the last fitted chunk (recent reply / active prompt) |

Prefill streams exact Q8_0 rows one full-attention layer at a time from
pinned host RAM into a device scratch and runs ordinary FlashAttention.
Decode/verify (`M = 1..12`) scores the coarse rows in code space, picks
the top `prefetch_n` rows per `(kv head, position)` with an early query
built `lead = 2` layers ahead, unions the selections of the verify
batch, deduplicates against the resident LRU, and asynchronously fetches
only the missing Q8_0 rows. The fused kernel evaluates:
1. non-resident coarse rows in code space (masked out of the precise
   branch),
2. resident exact rows,
3. the precise tail,
then merges with log-sum-exp. The inverse value transform is applied
once per chunk, not per row.

## 3. Exact memory budget for Inkling-2-Mini on a B580

Inkling-2-Mini: 8 Global visits, 8 KV heads, D = 128, 4 query heads per
KV head. K2V1, 8K chunks, 4 sinks, `resident_cap = 4096`.

| Item | Bytes/token | At 500K |
|---|---:|---:|
| Exact Q8_0 host rows (8 layers x 8 heads x 2 x 136 B = 17,408 B) | 17.0 KiB | **8.10 GiB** |
| K2V1 codes (8 layers x 8 heads x 48 B) | 3,072 B | **1.43 GiB** |
| Tables (8 layers x 16 slots x 17,920 B / 8,192) | 280 B | **0.13 GiB** |
| **Codes + tables in GDDR6** | 3,352 B | **1.56 GiB** |
| Resident 4,096 slots (4+4096+1 rows, 2 x 136 B, 8 layers x 8 heads) | - | **71 MiB** |

With the V-gain word and alignment the JetBrains build reports
**1,748 MiB** of codes + tables at 500K; the difference is ~70 MiB of
gain/padding. That is the real number: **~1.6-1.7 GiB in GDDR6**, not
220-280 MiB. The host side is **~9.7 GiB** at 500K (8.1 GiB exact rows +
1.56 GiB code/table mirrors), plus the ring and resident mirrors
(~0.2 GiB) - comfortably inside 32 GB RAM, but not the ~13 GiB figure
either.

Under the B580's 8,800 MiB cap, ~5.1 GiB of IQ2_S weights + ~1.6 GiB of
codes/tables + ~0.07 GiB resident + ~0.2 GiB scratch leaves roughly
1.8 GiB of headroom. Whether ONCE stays 12/12 at 500K therefore depends
on the measured weights/scratch, not on the codec: it is a bench
question, not an assumption.

## 4. Inkling-specific interactions

- **RelPos bias**: only the recent `rel_extent = 1024` tokens have a
  non-constant bias. For every coarse row (`dist >= 1024`)
  `rel_table[1024]` is a per-head constant equal to `-sink`. Coarse KVQ
  therefore needs no relative-bias lookup; the tail keeps the normal
  RelPos attention.
- **Attention sink**: the 4 first rows are pinned exact and masked from
  prefetch scoring. After merging coarse/resident/tail in log-sum-exp
  space, the virtual sink is folded as `o *= sigmoid(lse - sink)`.
- **`log(pos)` scaling (`tau`)**: on Global layers `tau` multiplies Q
  and R before attention. It changes the query Gram used as the K
  metric, which is one reason tables are fitted per chunk rather than
  once per prefix.
- **QK/R clipping**: Q and K are clipped before storage (Q with the
  learned per-head limit, K with the threshold), R with the relative
  threshold. KVQ stores the clipped K and uses the clipped/scaled Q in
  both the fit and the early query; R clipping affects only the tail
  RelPos path.
- **SWA vs Global**: KVQ applies only to the 8 Global visits. The 40
  SWA visits keep the 1,024-cell FP8 ring. During prefill the trailing
  `rel_extent` tokens stay precise in the ring (`rel_keep`).
- **Looped model**: the 8 Global visits are separated by 5 SWA+MoE
  visits each, which is a large prefetch window; this is why
  `lead = 2` can hide PCIe latency.

## 5. Port design for `zeink`

- `src/kvq.zig` (done): `eigh` (tred2/tql2), `allocBits`, `fitCov`,
  `fitBits`, `encodeRow`/`decodeRow`, `packRow`/`unpackRow`,
  `packTable`, Q8_0 row helpers, `vMetric`, `fitChunk`, `budget`,
  `PagePool` (lazy, holder-counted host pages), `ResidentPlanner`, the
  code-space attention reference and `KvqCache` (chunk pages holding the
  exact rows, K2V1 codes and tables, with `fitAndStoreChunk`).
- `kernels/kvq.cl` (done): `kvq_coarse_attn_sg16`, `kvq_q8_attn_sg16`,
  `kvq_attn_fused_sg16` (multi-chunk LSE + exact tail + one sink fold),
  and the zero-barrier `kvq_fast_part_sg16` + `kvq_lse_merge_sg16`,
  validated in `src/tests.zig`.
- Phase B2 store: Q8_0 rows in pinned host USM (reuse `MemPool` host
  pages), codes and tables in Elastic pages, a per-sequence page table,
  and the resident LRU/prefetch worker.
- Phase B2 kernels: `kvq_store` (Q8_0 + host mirror), GPU `kvq_fit`, an
  MMA/tiled `kvq_coarse`, `kvq_precise`, `kvq_merge`, `kvq_combine`,
  `kvq_final`, and a fused `kvq_score_topk`.
- Phase B2 engine: `KvMode.kvq` graph wiring, 8K-boundary invalidation
  for the prefix cache and `ReasoningCache`, a precise active tail for
  the partial chunk, and prefetch overlapped with the intervening
  SWA+MoE visits.

## 6. Qualification plan (not yet run)

1. `zig build test` (codec/fitter/budget/page-pool tests).
2. `zeink check fidelity`, `check spec --kvq`, `check prefix --kvq`,
   `check needle --kvq` once the kernels exist.
3. `--kvq --ctx 500000` at 64K/128K/256K/500K, reporting prefill and
   decode tok/s, ONCE residency and WDDM eviction.

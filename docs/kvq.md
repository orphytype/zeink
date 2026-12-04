# KVQ: two-tier KV cache for `zeink`

Native port of the `--kvq` design from **JetBrains Hardware's llama.cpp**
(`inkling2-mini-500k` branch, `docs/development/kvq-algorithm.md`,
`src/llama-kvq-{codec,pack,fit,pool,store}.cpp`,
`ggml/src/ggml-cuda/kvq-{attn,fit}.cu`).

Original design and implementation: **Stanislav Erokhin** and
**Vladimir Sotnikov** at JetBrains, MIT License. The Zig codec in
`src/kvq.zig` follows their transform, water-filling and packing rules.

`--kvq` enables KVQ for the eight Global visits and defaults to the 340,000-token cap. Prefill streams
exact Q8_0 pages through XMX attention. Decode and DFlash verification share
the SG16 packet path across three query heads per KV head. DFlash verification
also shares packet loads across pairs of query rows. The resident tier
holds four sinks and 4,096 exact rows per visit and KV head, combining
rows ranked by final prefill queries, rare token matches, and rows spread
across the prefix. The
recent RelPos window and open chunk also stay exact. `--kv6` remains the default.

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
- The bit budgets are 32 B for K and 16 B for V. Each coordinate stays
  inside one byte, and bytes are interleaved across 16-row SIMD tiles.
  Fixed storage allows 36 B for K and 18 B for V to accommodate padding.
  A table holds the int8 inverse, `step*scale`, mean, bit widths, and
  the byte-field descriptors.

The fit is deterministic and per-chunk: a chunk's tables depend only on
its own Q8_0 rows and statistics, so truncation, rollback and prefix
sharing are exact.

## 2. Two tiers

| Tier | Where | Contents |
|---|---|---|
| Coarse | GDDR6 | K2V1 codes + per-chunk tables for every fitted row |
| Precise store | pageable host RAM | exact Q8_0 K/V rows of the same positions |
| Resident | GDDR6 | 4 sinks + `resident_cap` exact Q8_0 rows per `(layer, kv head)` + 1 trash slot |
| Ring/tail | device rings | rows after the last fitted chunk (recent reply / active prompt) |

Prefill streams pageable host Q8_0 pages through a reusable device buffer
and runs XMX FlashAttention. At a chunk boundary the CPU fits K using the
clipped query Gram and V using the output-weight Gram and mean gate. It
samples every 64th token for the metrics and uses every exact K/V row.
After upload to Elastic pages, temporary host packet storage is freed.

Decode and verify (`M = 1..12`) merge three disjoint sets: nonresident
sealed rows from K2V1 packets, resident rows in Q8_0, and exact open-chunk
and recent RelPos rows. The inverse value transform runs once per chunk.

## 3. KVQ allocation at 340,000 tokens

Inkling-2-Mini has 8 Global visits and 8 KV heads per visit. At 340,000
tokens the cache can hold 41 sealed chunks and one unsealed chunk. The following
values are capacities calculated from the chunk layout.

| Allocation | Size |
|---|---:|
| Exact Q8_0 host capacity, rounded to 42 chunks | 5,712 MiB |
| Sampled Q/gate rows for 42 chunks | 504 MiB |
| Sealed packet and table payload | 1,198.0 MiB |
| Elastic VRAM pages occupied by the packet payload | 1,312 MiB |
| Resident tier | 68.1 MiB |
| Exact active-tail and RelPos rings | 153.3 MiB |

The total also includes fixed attention scratch, the host transfer buffers,
and model weights. `zeink bench --kvq` prints the actual allocations.

## 4. Inkling-specific interactions

- **RelPos bias**: only the recent `rel_extent = 1024` tokens have a
  non-constant bias. For every coarse row (`dist >= 1024`)
  `rel_table[1024]` is zero. Coarse KVQ
  therefore needs no relative-bias lookup; the tail keeps the normal
  RelPos attention.
- **Attention sink**: the 4 first rows are pinned exact and masked from
  the coarse branch. After merging coarse/resident/tail in log-sum-exp
  space, the virtual sink is folded as `o *= sigmoid(lse - sink)`.
- **`log(pos)` scaling (`tau`)**: on Global layers `tau` multiplies Q
  and R before attention. It changes the query Gram used as the K
  metric, which is one reason tables are fitted per chunk rather than
  once per prefix.
- **QK/R clipping**: Q and K are clipped before storage (Q with the
  learned per-head limit, K with the threshold), R with the relative
  threshold. KVQ stores the clipped K and uses the clipped/scaled Q in
  both the fit and the attention score; R clipping affects only the tail
  RelPos path.
- **SWA vs Global**: KVQ applies only to the 8 Global visits. The 40
  SWA visits keep the 1,024-cell FP8 ring. During prefill the trailing
  `rel_extent` tokens stay precise in the ring (`rel_keep`).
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
- `src/kvq_runtime.zig`: lazy host pages, exact tail rings, fitting and
  Elastic uploads, resident planning, and GPU dispatch.
- `src/engine.zig`: graph capture keys include KVQ launch geometry. Rewind
  releases superseded packet pages and restores exact tail rows across
  chunk boundaries. Prompt snapshots retain resident selections, and
  isolated side requests use separate sequence state.

## 6. Qualification commands

1. `zig build test` (codec, page pool, and GPU parity).
2. `zeink check spec --kvq`, `zeink check prefix --kvq`, and
   `zeink check needle --kvq`.
3. `zeink bench --kvq --ctx 340000 --depth 16384 --depth 65536` reports
   prefill, verify latency, and memory at the two checkpoints.

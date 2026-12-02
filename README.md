# zeink

zeink runs Thinking Machines Lab's Inkling-2-Mini, a roughly 26B-parameter looped MoE, on a 12 GB Intel Arc B580. The engine uses Zig 0.17.1, the Intel Level Zero C ABI, and native GenISA kernels compiled offline with `ocloc` for `bmg_g21`. Decode uses SG16 DP4A, while prefill uses Xe2 XMX DPAS. The executable needs no Python, CMake, or llama.cpp at runtime. [Inkling-2-Mini model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

- **.zeink** packs all 48 MoE expert tensors in IQ2_S at their original byte sizes and preserves native GGUF dense projections. The engine reads the GGUF v3 container directly.
- **Generation (`--fast` default ON for `serve`, `--slow` / `--exact` for unmodified exact baseline)** uses DC-centered orthogonal `WHT-KV4` Global KV (`1,056 B/tok` -> `15,887` tok/16 MiB Elastic page, doubling GDDR6 capacity to ~64K–79K tokens with zero Host-USM spill), `WHT-2bit-sketch` + page-centroid sparse decode past 10K, batch-invariant `WS3P` stage-differential MoE routing (`[m85, tk2, m70, m75, m85]` with decoupled geometric renorm), thinking-only `L17-Coda` steering (`scale = 5.0`, 0.000% effect outside `<|content_thinking|>`), native DFlash 2 block-diffusion drafting with exact Leviathan rejection sampling, and native agent sampling defaults (`temperature = 1.0, top_p = 0.95, top_k = 64`). `LoopCD` is opt-in (`--loopcd`, default OFF). All 3 core loop cycles always run.
- **Vision and serving** support a GPU `mmproj` encoder, BLAKE3-keyed multimodal prefix caching, a 4-slot strict in-memory `PromptState` snapshot ring (abort-safe and exact across stripped-`<think>` multi-turn rewinds, including WHT-KV4 per-head DC mean), and an OpenAI-compatible `/v1/chat/completions` endpoint. Prompts and streaming tool-call deltas are driven directly by vendored official `llama.cpp` (`b12855`) C++17 Jinja + Inkling PEG parser + `common_chat_msg_diff` compiled straight into `zeink.exe` via `zig c++` against the verbatim `tokenizer.chat_template` loaded from the GGUF/`.zeink` metadata. Zed, OpenCode, and Cline can use the local endpoint.

## Arc B580 measurements

IQ2_S, Windows, ReleaseFast. Decode medians are from three samples at T=0.7 with a 2,048-token prefix.

| Workload | Measured result |
|---|---:|
| Prose chat (2K) | 37.3 tok/s |
| SVG/code (2K) | 108.5 tok/s |
| 40K decode (`--fast`: WHT-KV4 + WHT-2bit-sketch + WS3P, `host_kv_pages=0`) | 46.2 tok/s |
| 64K decode (`--fast`, 65,589 tok, 3/3 needle recall, `host_kv_pages=0`) | 47.3 tok/s |
| 64K prefill (65,589 tok, XMX paged WHT-KV4 FA) | 671.7 tok/s |
| Warm M=8 verify | 45.2 ms |
| DFlash 2 draft at M=8 | 6.67 ms |
| 4,096-token prefill, packed IQ2_S | 850.3 tok/s |
| Uncached 240K prefill, IQ2_S | 225.8 tok/s |

The 240K run kept all 12 ONCE layers in GDDR6 within a 9,400 MiB allocation cap. It recorded zero unstaged KV pages. Zeink stages spilled FP8 KV from host USM before attention. Working-set trimming brought the process working set to roughly 3.3 GB in resident-model measurements. The allocation cap tracks Zeink's VRAM pool.

## Quickstart

Use Windows x64, an Intel or AMD CPU with AVX2 and FMA, and a Battlemage GPU with a current Intel graphics driver and Level Zero loader. To build, install Zig 0.17.1 and Intel `ocloc`. Put both on PATH, or set `OCLOC` to the full compiler path.

Download the main model. The drafter and projector are optional.

| Role | Filename and source |
|---|---|
| Main | [Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/blob/main/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf) |
| DFlash 2 | [Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/blob/main/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf) |
| Vision | [mmproj-Inkling-2-Mini-BF16.gguf](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/blob/main/mmproj-Inkling-2-Mini-BF16.gguf) |

Put the files in `models/`. Double-click `Start-Zeink.cmd` to build if needed and serve at `http://127.0.0.1:8080/v1` with a 240,000-token context. You can also build and pack from PowerShell.

```powershell
zig build install -Doptimize=ReleaseFast
$base = '.\models\Inkling-2-Mini-GSQ-RCO-IQ2_S'
.\zig-out\bin\zeink.exe --pack "$base.gguf" "$base.zeink"
.\Start-Zeink.ps1
```

The packer requires a new output filename. For an upgrade, pack to a new file and replace the old `.zeink` after the command succeeds. The launcher prefers the packed sibling when present. Use `-NoZeink` to select GGUF. Existing expert-only packs still load. If a previously packed file contains dense tiles, regenerate it from the original GGUF.

### Launcher

`Start-Zeink.cmd` is the one-click wrapper: it sets a UTF-8 console, moves to the repository directory, calls `Start-Zeink.ps1`, and pauses on a non-zero exit so a missing model or busy port stays readable. `Start-Zeink.ps1` builds `zig-out\bin\zeink.exe` only when that binary is missing.

| Switch | Effect |
|---|---|
| `-Model <path>` | Explicit GGUF or packed `.zeink` path (highest discovery priority) |
| `-MidModel` / `-QualityModel` | Q2_K_XL / IQ3_S profile instead of the default IQ2_S |
| `-NoZeink` | Select `.gguf` even when a packed `.zeink` sibling exists |
| `-NoDraft` / `-NoVision` | Skip the DFlash 2 drafter / `mmproj` projector |
| `-Context <n>` | Context length, default `200000` |
| `-HostAddr <addr>` / `-Port <n>` | Bind address and port, defaults `127.0.0.1` / `8080` |
| `-Help` / `-DryRun` | Show usage, or print the resolved command without launching |

Any remaining arguments go to `zeink.exe` unchanged, so every CLI flag works: `.\Start-Zeink.ps1 --info` or `.\Start-Zeink.ps1 --bench-decode --depth 2048 --temperature 0.7`. The default profile is IQ2_S with its `.zeink` sibling when present.

Explicit CLI paths take precedence. Set `ZEINK_MODELS_DIR` to choose a default directory. With the variable unset, Zeink checks `models/`, the parent directory, and `%USERPROFILE%\llm` in order. Missing optional draft weights disable DFlash 2.


## Memory & precision overhaul (before / after)

| Metric | Before | After |
|---|---:|---:|
| WDDM allocation cap | 9,400 MiB | auto ~10,650 MiB |
| Permanent paged-KV staging slab | 435 MiB | 0 MiB (borrowed per prefill) |
| FP8 KV resident in GDDR6 | ~30,840 tokens | ~135,000+ tokens |
| PCIe 4.0 x8 hammering past 30.8K | yes | no small-batch staging |
| DFlash 2 drafter weights | ~501 MiB Q8_0 | Q8_0 (fast) / ~387-410 MiB Q6_K |
| Q8_0 selector codebooks | 8-bit | 8-bit / mixed Q6_K,Q8_0 supported |
| ViT projector | 640 MiB BF16 | ~320 MiB Q8_0 |
| Vision elastic borrow | 40 pages | 24 pages |
| Decode split-K at 32K/64K | 32 | 64 |

The launcher exports `NEOReadDebugKeys=1`, `OverrideMaxMemAllocSize=4294967295`, and `ZE_FLAT_DEVICE_HIERARCHY=FLAT` before starting `zeink.exe` so Level Zero can make large flat device allocations.

**Verification status:** `zig build install -Doptimize=ReleaseFast` compiles C++17 `llama.cpp` (`b12855`) Jinja/PEG + Zig + Xe2 `WHT-KV4`/`WS3P`/`L17-Coda` kernels cleanly into a single standalone `zeink.exe`. Measured on Intel Arc B580:
- `--slow --spec-check 32` & `--fast --spec-check 32`: **32/32 exact token matches**, `M=1 vs M=12` **`max|dlogit| = 0.000e0`** (1536/1536 shortlist exactness), 74.3% DFlash 2 accept, tree rollback **`0.000e0`**.
- `--slow --prefix-check`: 3-step multi-page (`S1=17,947 -> S2=26,129 -> S3=33,054` spanning 3 WHT-KV4 pages + 64-part Global decode merge + 1,500-tok SWA-wrapping `<think>` + 0-tok client abort + stripped-thinking rewind) — **0/128 ID mismatches, `max|dlogit| = 0.000e0`** across all 3 steps and `+1` >33K decode.
- `--fast --needle-64k`: **3/3 exact verbatim needle recall** at 10% / 50% / 90% depth inside **65,589 tokens**, **`46.2 tok/s`** at 40K and **`47.3 tok/s`** at 64K with **`host_kv_pages = 0`** (zero PCIe spill!).
- `tools/chat_roundtrip.py`: passes forced, same-turn thinking+tool, multi-turn tool-result, AND live **14K–16K-token 4-turn streaming agent loop** with `--fast` ON (`0 -> 14,575 -> 14,690 -> 15,863` cached snapshot hits, crisp `L17-Coda` completions: 52 tok -> 1,153 tok `index.html` -> 33 tok -> 133 tok summary).

### Official `llama.cpp` (`b12855`) Chat Template & Inkling PEG Streaming Parser

`src/third_party/llama_chat/` vendors the official `llama.cpp` (`b12855`) C++17 Jinja runtime (`common/jinja/*`), `nlohmann::json`, token-aware PEG parser (`common/peg-parser.*`, `common/chat-peg-parser.*`), Inkling-2 grammar (`common/parsers/inkling.cpp`), and `common_chat_msg_diff`, bridged cleanly via `src/third_party/llama_chat_bridge.{h,cpp}` and `src/chat.zig`:

- `tokenizer.chat_template` is loaded verbatim from the `.zeink` / `.gguf` metadata at startup; raw incoming HTTP JSON goes straight into `nlohmann::json` + official `llama.cpp` Jinja (with `developer -> system`, content parts, `tool_calls[].function.arguments` JSON canonicalization, and `tool_call_id` name lookup).
- Assistant generation uses Inkling-2's native empty generation prompt (the model opens `<|message_model|>...` itself, keeping multi-turn prefixes monotonic even when client harnesses strip `reasoning_content`), and streams exact OpenAI SSE deltas (`reasoning_content`, `content`, `tool_calls` diffs, `finish_reason`) via `common_chat_msg_diff::compute_diffs`.
- **Strict 4-slot `PromptSnapshotRing` (`src/server.zig`, `src/engine.zig`):** `prefillPrompt` never reuses `matched > 0` unless either (A) live GPU state is valid and `matched == engine.cur_seq_len` (pure append, zero rewind), or (B) an exact in-memory `PromptStateSnapshot` (192 `ShortConv4` histories, 40 `SWA (1024)` rings, `DFlash 2` KV + bounds) captured at exact `snap.seq_len == matched` is restored (invalidating any snapshot deeper than `matched`). Client aborts invalidate `live_valid` without touching clean snapshots. SWA XMX Flash Attention aligns `k_begin`/`k_start` to global 16-key boundaries so cached prefix resumes are `0.000e0` bit-identical at arbitrary token offsets.
- `RAD-1` history drafting has been removed completely; speculative decoding uses only mathematically lossless `DFlash 2` + exact Leviathan rejection sampling.
- `loopcd_rescore_sg16` bypasses rescoring whenever any special control token (`>= 200000`) is plausible (`p_rel >= beta`), so structural chat/tool transitions are never distorted.

Four checks pin the behavior:

- `zeink --render-chat request.json` prints the verbatim GGUF template render via `llama.cpp b12855` Jinja without touching the GPU; `tools/chat_template_parity.py` verifies byte-for-byte parity (1,269/1,269 bytes) and asserts all 34/34 `<|...|>` tags tokenize to single control IDs `>= 200000`.
- `zeink --prefix-check` runs a 6-step SWA-wrapping multi-turn tool conversation on GPU (1,500+ `<think>` tokens decoded after every step + simulated 0-token client aborts + stripped-`<think>` rewinds on Steps 2..6) comparing the production 4-slot `PromptSnapshotRing` against fresh cold `engine.resetState()` prefill on every step, asserting `max|dlogit| = 0.000e0` and `0/128` ID mismatches on all 6 steps.
- `zeink --spec-check` verifies M=1 vs M=12 batching parity (`0.000e0`), 32/32 exact DFlash 2 greedy matches, and tree commit rollback (`0.000e0`).
- `tools/chat_roundtrip.py` boots `zeink.exe` and runs forced tool, same-turn thinking+tool, replayed tool-result, and a live 14K-token 4-turn streaming DeepSeek-style agent loop with a divergent 0-token client abort between Turn 1 & Turn 2 (`bash` -> abort -> `write_file` -> `bash` -> final summary).

### CLI

| Flag | Purpose |
|---|---|
| `--model <path>` | Load a GGUF or packed .zeink model |
| `--draft <path>` / `--no-draft` | Select or disable the DFlash 2 drafter |
| `--mmproj <path>` | Select the vision projector |
| `--pack <input.gguf> <output.zeink>` | Write a packed model |
| `--host <addr>`, `--port <n>`, `--context <n>` | Configure the HTTP listener and context limit |
| `--dump-requests <dir>` | Dump raw incoming `/v1/chat/completions` & `/v1/prefill` JSON bodies to `<dir>/req_NNNN_*.json` |
| `--fast` / `--slow` (`--exact`) | Flagship preset (DEFAULT ON for `serve`: WS3P + L17-Coda 5.0 + WHT-KV4 Sparse) vs exact 3-pass top-8 dense baseline |
| `--think-compress <f>` | Override thinking-only L17-Coda steering scale (`0.0` = off, default `5.0` under `--fast`) |
| `--loopcd` | Opt in to LoopCD contrastive rescoring (default OFF) |
| `--needle-64k` | Run 40K/64K decode benchmark + 65,536-token 3-needle verbatim recall check (10%/50%/90%) |
| `--spec-check 32 --slow` | Check batch logits (`0.000e0`), greedy speculative output, and tree rollback |
| `--prefix-check --slow` | Verify 3-page (`17.9K -> 33K`) SWA-wrapping + 64-part decode + abort bit-exactness (`0.000e0`) |
| `--render-chat <request.json>` | Print the exact GGUF chat-template render (no GPU) |
| `--tokenize-chat <request.json>` | Print the template + generation prompt and its token IDs (no GPU) |
| `--profile --depth 2048` | Measure synchronized M=1 and M=8 verify buckets |
| `--bench-decode --depth 2048 --temperature 0.7 --bench-samples 6` | Run the chat and SVG decode benchmark |
| `--bench-prefill --depth 4096` | Measure 4K prefill throughput |

Run `zig build install test -Doptimize=ReleaseFast` for the full suite. Tests that need GGUF fixtures skip when those files are missing. Xe2 kernel tests need a Level Zero device.

### Zed

Merge this into your Zed settings and select **Inkling 2 Mini (Zeink)** in the Agent Panel. If Zed requires an API key for this local endpoint, use `local`. [Zed OpenAI-compatible endpoint configuration](https://zed.dev/docs/ai/use-api-access#openai-compatible-endpoints)

```json
{
  "language_models": {
    "openai_compatible": {
      "zeink": {
        "api_url": "http://127.0.0.1:8080/v1",
        "available_models": [
          {
            "name": "inkling-2-mini",
            "display_name": "Inkling 2 Mini (Zeink)",
            "max_tokens": 200000,
            "max_output_tokens": 131072,
            "capabilities": {
              "chat_completions": true,
              "max_tokens_parameter": true,
              "tools": true,
              "images": true
            }
          }
        ]
      }
    }
  }
}
```

## Кратко по-русски

zeink запускает Inkling-2-Mini на Intel Arc B580 12 ГБ через Zig и Level Zero. Скачайте IQ2_S и положите его в `models/`, затем запустите `Start-Zeink.cmd`. Для DFlash 2 и изображений добавьте черновик и `mmproj` из таблицы. Пакет `.zeink` можно собрать командой `--pack`. Клиенты OpenAI API подключаются по адресу `http://127.0.0.1:8080/v1`.

## License & Attribution

[GPL-3.0-or-later](LICENSE) for Zeink.

Portions of the long-context KV compression, sparse retrieval, stage-differential routing, and thinking-only effort-circuit steering are ported from [Eriskii/erisinky](https://github.com/Eriskii/erisinky) (Copyright (C) 2026 Eris, GPL-3.0-or-later), including `assets/think_effort_l17.f32` and the `WHT-KV4`, `WHT-2bit-sketch` + page centroids, `WS3P`, and `L17-Coda` algorithms. See [LICENSE-ggml](LICENSE-ggml) for the GGML-derived quantization tables and [stb_image.h](src/third_party/stb_image.h) for the vendored image decoder's license. Model downloads carry their own terms.


## Flagship `--fast` Preset (`WHT-KV4` + `WHT-2bit-sketch` + `WS3P` + `L17-Coda`) & Strict 4-Slot Snapshots

`--fast` is ON by default for `serve` and `Start-Zeink.ps1`; pass `--slow` / `--exact` (or `-Slow` / `-Exact`) for the unmodified exact 3-pass top-8 dense baseline. Native agent sampling defaults are `temperature = 1.0, top_p = 0.95, top_k = 64` when omitted by clients, and `LoopCD` is OFF by default (`--loopcd` opt-in).

### 1. DC-Centered `WHT-KV4` + `WHT-2bit-sketch` + Background Centroids (`--sparse-kv`, default ON under `--fast`)
All 8 Global KV layers store orthogonal Rademacher + Walsh-Hadamard rotated, DC-centered 4-bit KV (`1,056 B/tok`, 16-byte aligned -> `15,887` tokens per 16 MiB Elastic page, doubling GDDR6 capacity to ~64K–79K tokens with zero PCIe spill!). Per-head key DC means (`16 KiB`) are calibrated once at `pos0 = 0` over the first 256 tokens with exact attention-sink adjustment (`eff_sink = sink - dot(q, mu)`). Compact `KvPageWht2` summaries (`416 B/head/page`: 8 sub-block WHT-2bit Lloyd-Max sketches + WHT-4bit K/V centroids) score far pages in WHT space, selecting pinned early anchors + Top-128 far pages (`8,192` sharp far tokens) + `1,024` local window tokens + background centroids for unselected far pages in 32-way split-K decode.

### 2. `WS3P` Stage-Differential Batch-Invariant MoE Routing (`--ws3p` / `--turbo-fast`, default ON under `--fast`)
`router_topk8_sg16` keeps all 3 recurrent core passes intact and applies per-token batch-invariant stage routing `[m85, tk2, m70, m75, m85]` (Prelude `0..5` mass `0.85` min-3; Core Pass-0 `6..17` `top-2`; Core Pass-1 `18..29` mass `0.70` min-2; Core Pass-2 `30..41` mass `0.75` min-2; Coda `42..47` mass `0.85` min-3) with decoupled geometric renormalization (`damp = 50%`), preserving `M=1 == M=12` bit-exactness (`0.000e0`).

### 3. Thinking-Only `L17-Coda` Steering (`--think-compress 5.0`, default ON under `--fast`)
Embeds `assets/think_effort_l17.f32` (`2,304` F32s) and applies `steer_l17_coda_sg16` strictly at Pass-2 L17 exit -> Coda (`ip = 18..23`), gated strictly to `<|content_thinking|>` tokens (with per-row verify-batch exit guards so text, code, and tool calls see `0.000%` perturbation).

### 4. Strict 4-Slot In-Memory `PromptSnapshotRing`
4 host-RAM snapshot slots capture exact `ShortConv4` (192 histories), `SWA (1024)` (40 rings), `WHT-KV4` DC mean (`16 KiB`), and `DFlash 2` KV state at the end of every clean prefill. Multi-turn rewinds and 0-token client aborts strictly restore only an exact-length matching snapshot (`max|dlogit| = 0.000e0` across 3 WHT-KV4 pages `17.9K -> 33K` + 64-part decode merge in `--prefix-check`).

### BM=8 INT8 XMX DPAS verify experiment (measured, slower — not wired in)

`xmx_i8_linear_iq4xs_bm8_sg16` in `kernels/kernels_xmx.cl` is a register-only
`BM=8` IQ4_XS linear kernel: each SG16 lane holds two int8 activations per row in
`short8`, one output column's 32 int8 weights in `int8`, and one
`intel_sub_group_i8_i8_matrix_mad_k32` computes the exact int32 dot of a
32-element sub-block for all eight rows. No SLM and no activation buffer are
needed. Verified against `linear_iq4xs_m1_sg16` in `src/tests.zig` at M=4/8/12:
`max_diff` is 2.4e-7 to 4.8e-7 (within the 1e-6 gate, but not literally 0).

Measured on Arc B580 at M=8, N=1024, K=2304 (200 synchronized launches):
`xmx_i8_linear_iq4xs_bm8_sg16` 0.085 ms vs production `linear_qk_m8_sg16`
0.027 ms and eight `linear_iq4xs_m1_sg16` launches 0.060 ms. The DPAS path is
roughly 3x slower because the 72 dependent k=32 systolic steps plus in-kernel
LUT dequantization cost more than DP4A's 8-row batched loop at this batch size.
Per the qualification rule it is **not dispatched by the engine**; the grouped
`.zeink` MoE kernels were not extended because the simpler linear case already
fails the speed gate. The kernel and its parity test are kept as a documented
experiment.

### MoE bandwidth probe + `count == 1` DN fast path

`--bench-moe` replays a real packed `.zeink` layer (`moe_plan` + grouped GU +
quantize + grouped DN + reduce) at M=1 and M=8 and prints effective GDDR6
bandwidth. Arc B580, layer 0 (`z_gu_iq1_s` / `z_dn_q2_0`):

| Stage | Before | After |
|---|---:|---:|
| M=1 total | 0.113 ms / 126 GB/s | 0.083 ms / 171 GB/s |
| M=8 GU | 0.293 ms / 181 GB/s | 0.293 ms / 181 GB/s |
| M=8 DN | 0.355 ms / 107 GB/s | **0.232 ms / 164 GB/s** |
| M=8 total | 0.647 ms / 141 GB/s | **0.543 ms / 167 GB/s** |

The win comes from a `count == 1` fast path in `ZEINK_DN_BODY`
(`kernels/kernels_dp4a.cl`): at M=8 most of the ~51 active experts serve one
token, but the old loop always ran four accumulators and four dp4a chains per
step. The single-token path uses one accumulator and returns after the nine
blocks. `--spec-check 32 --exact` stays 32/32 with max|dlogit|=0.000e0.

Diagnosis of the other suspected killers: `moe_plan_sg16` **already** emits a
compact `u_exp/u_off/u_cnt` list and both GU and DN kernels early-exit before
touching memory when `ug >= n_uniq`, so the grid is `min(128, m*8)`, not 128.
The `.zeink` IQ1_S grids are read directly from global memory (`OFF_IQ1S`), so
the per-workgroup `iq_grids` SLM copy applies to other codecs but not this
layer. `fillZero` is only used for `b_is_img` and the small ShortConv history
buffers — there is no per-visit megabyte-scale memset. Raising GU `local` from
64 to 128 for IQ1_S measured slightly slower (170 vs 175 GB/s) and was
reverted.

### Looped-core MoE + DFlash 2 draft profiling (`--bench-moe` / `--bench-dflash`)

`--bench-moe` now enumerates **every distinct packed codec** (L0 plus the looped
core L6..17), not just layer 0. Arc B580, M=8, ~51 active experts:

| Layer / codec | GU GB/s | DN GB/s | total ms |
|---|---:|---:|---:|
| L0 `iq1_s`/`q2_0` | 177 | 164 | 0.53 |
| L7 `iq2_xxs`/`q2_0` | 68 | 165 | 1.28 |
| L8 `iq2_xs`/`iq4_nl` | 76 | 197 | 1.42 |
| L10 `iq2_s`/`iq4_nl` | 81 | 192 | 1.44 |
| L12 `iq1_m`/`q2_0` | 177 | 158 | 0.57 |

So the real looped-core bottleneck is **GU on IQ2_* codecs (62-81 GB/s)**, not
DN (already 158-205 GB/s). Three hypotheses were measured and rejected:

- **Per-workgroup `iq_grids` SLM copy + barrier:** replacing the `DP_SLM_IQ2*`
  local arrays with direct `global const` reads (L1/L2-cached, like IQ1_S) changed
  M=8 GU by <1% (1.276 -> 1.276 ms on L7). Not the bottleneck.
- **Wider workgroups (local 64 -> 256) for IQ2_*:** crashed the device
  (Level Zero 0x70000001); reverted.
- **Pure `count == 1` GU fast path:** worth ~2% (L7 1.276 -> 1.250 ms, L8
  1.419 -> 1.395 ms); kept.

`--bench-dflash` breaks down the draft (Arc B580, 200 reps):

```
[bench-dflash] total 6.67 ms | 200K head 1.06 ms (232 GB/s) | 5 layers 5.61 ms
               dense weights 397 MB -> 74 GB/s effective (446 GB/s peak)
```

The 200K IQ4_XS head is **not** the problem (1.06 ms at 232 GB/s). Its IQ4_NL
codebook gathers index `constant` memory with a per-lane nibble; replacing them
with sub-group shuffles (each lane seeding one codebook entry) measured 2.87 ms /
85 GB/s, so IGC's constant path is not spilling and the table version stays.
`--spec-check 32 --exact` remains 32/32 at max|dlogit|=0.000e0. The five dense
Q8_0 layers stream 397 MB at only **74 GB/s effective**; at the 446 GB/s the
dense `linear_qk_m8` path reaches, that traffic would take ~0.9 ms. Closing that
gap is the remaining draft opportunity.

### Breakthrough attempts (measured, reverted where regressive)
Tried tighter Turbo Fast tau=0.68/max_k=4 on Loop-2/3+Coda and default 8-row DFlash tree. Measured at 2K T=0.7: tau-only 29.9/75.9 tok/s, tree+old tau 29.0/77.3, versus restored 34.8/80.0 tok/s with both reverted; tree acceptance fell to ~22%. Both are therefore NOT default: --draft-tree stays opt-in (with --no-draft-tree), turbo router remains tau=0.77/min_k=2. XMX DPAS verify and confidence-gated loop exit were NOT implemented (VERIFY_MAX_ROWS=12 / DFLASH_BLOCK=8, no cheap mid-graph confidence probe). --exact gate stays 32/32 0.000e0. Quality gate: generated fib() parses with ast.parse and standalone <svg> parses with ElementTree at T=0.7.


### Measured Split-K Sparse benchmark (Arc B580, IQ2_S.zeink, T=0.7, 32-way split-K + k_attn_merge, auto VRAM cap 10,100 MiB)
When --sparse-kv ON (8 pinned anchors + 104 Quest middle + 16 tail = 8,192 tokens), 32K decode:
- chat: 32.6 tok/s (verify ~61 ms) vs dense --no-sparse-kv 22.2 tok/s (verify ~115 ms)
- SVG/code: 76.6 tok/s (verify ~65 ms) vs dense 51.6 tok/s (verify ~92 ms) -> +48%
depth 65536: chat 31.9 tok/s (verify ~58 ms), SVG/code 67.1 tok/s (verify ~75 ms) - flat O(1) Global attention. Quest scoring is parallel across 8 SG16 subgroups (scores cached once, 2 barriers/pick); sparse attention uses 8 KV-heads x 32 split-K x m-groups workgroups saturating all 20 Xe-cores and the existing relpos_gqa_merge_decode. Auto VRAM cap clamped to 10,100 MiB (total - 1,750) to avoid 10.8 GB WDDM eviction; use --trace-prefill for pos/vram progress.



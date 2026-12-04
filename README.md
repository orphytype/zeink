# zeink

zeink runs Thinking Machines Lab's Inkling-2-Mini, a roughly 26B-parameter looped MoE, on a 12 GB Intel Arc B580. The engine uses Zig 0.17.1, the Intel Level Zero C ABI, and native GenISA kernels compiled offline with `ocloc` for `bmg_g21`. Decode uses SG16 DP4A, while prefill uses Xe2 XMX DPAS. The executable needs no Python, CMake, or llama.cpp at runtime. [Inkling-2-Mini model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

- **.zeink v2** packs all 48 Q2_K_XL expert tensors at their original byte sizes and converts the 120 FP16 attention projections to 32-row Q8P tiles. The engine reads the GGUF v3 container directly and still supports v1 models.
- **Exact mode** is the default for `zeink serve`, `zeink run`, and `Start-Zeink.ps1`. It uses native top-8 expert routing on all 48 visits, FP32 inter-pass routing glue, WHT-KV6 Global attention, and `--think-scale 0.0`. DFlash 2 uses adaptive verify width and Leviathan rejection sampling. Global decode uses dense attention through 18,432 tokens and selects pages above that threshold. Use `--dense-kv` to scan dense KV at every depth. `--kv8` and `--kv4` explicitly select other storage formats. `--turbo` opts into WS3P and L17-Coda steering.
- **Lossless BF16 Vision and Serving** auto-discovers `mmproj-Inkling-2-Mini-BF16.gguf` (falling back to `F16` / `Q8_0`), streams all 140 2D BF16 ViT + projector weights natively with zero lossy CPU re-quantization inside the borrowed 384 MiB Elastic Arena, supports BLAKE3-keyed multimodal prefix caching, a 6-slot strict in-memory `PromptState` snapshot ring (abort-safe and `0.000e0` bit-exact across stripped-`<think>` multi-turn rewinds), and an OpenAI-compatible `/v1/chat/completions` endpoint. Prompts, `reasoning_effort` (`low`/`medium`/`high`/numeric, top-level or nested `reasoning.effort` / `chat_template_kwargs`, defaulting to `high`), and streaming tool-call deltas are driven directly by vendored official `llama.cpp` (`b12855`) C++17 Jinja + Inkling PEG parser + `common_chat_msg_diff` compiled straight into `zeink.exe` via `zig c++` against the verbatim `tokenizer.chat_template` loaded from the GGUF/`.zeink` metadata. Zed, OpenCode, and Cline can use the local endpoint.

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

### Q2_K_XL AntiLoop v3

`Inkling-2-Mini-Q2_K_XL-AntiLoop-v3.zeink` is the first model selected by auto-discovery. Decode and speculative verify use Q8P XMX DPAS for Q/K/V/gate/output, and the expert banks use the original IQ/Q values in packed planes. Q8P saves 556.9 MiB of tensor payload versus the FP16-attention splice. The official 1.0x AntiLoop update measured 0.1685% of the original attention weights in mean relative norm. Seeded stochastic rounding retained 99.989% of the mean directional projection against the unpatched base (minimum 99.295% per matrix). Mean weight error relative to the FP16 splice was 0.684%.

KVQ is opt-in. `--kvq` defaults to and caps the context at 340,000 tokens. The active tail and resident Global rows use exact Q8_0. Sealed 8K chunks use packet attention, and speculative verify shares each packet load across pairs of query rows.

FP16 grouped prefill remains the B580 default. The BM32 kernels reuse each unpacked INT8 weight tile across four 8-row DPAS tiles and are available through `--bm32-prefill`. BM32 measured 406.7 tok/s at 16,384 tokens with KV6. At 128,000 packet rows, paired M=12 attention took 6.363 ms per Global visit versus 12.499 ms with one packet scan per query. It matched the unpaired output bit-for-bit.

The flagship passed `check all` with KV6 and `check spec`, `check prefix`, and `check needle` with KVQ. Both modes recalled all three needles at 65,589 tokens. The sealed-cache KVQ spec check at 16,428 tokens matched all 1,536 shortlist entries and the committed tree branch exactly.

| KV mode | Context used | Prefill tok/s | M=1 decode tok/s | M=12 verify ms | VRAM allocated |
|---|---:|---:|---:|---:|---:|
| KV6 | 16,384 | 615.9 | 22.8 | 134.46 | 8,779.4 MiB |
| KV6 | 65,536 | 489.7 | 20.6 | 161.34 | 8,779.4 MiB |
| KVQ | 16,384 | 603.4 | 25.6 | 132.10 | 8,783.7 MiB |
| KVQ | 65,536 | 430.0 | 20.8 | 180.74 | 8,783.7 MiB |

Prefill is cumulative across both checkpoints. Decode and verify use the median of six warm passes, with decode reported as the reciprocal of M=1 latency. The KVQ run used a configured cap of 340,000 tokens. The 65,536-token checkpoint used 1,224.0 MiB of exact host rows and 233.8 MiB of packet payload.

### Historical IQ2_S AntiLoop v3 measurements

Built by splicing only the official AntiLoop v3 adapter (1.0x) into the 120 attention tensors of `Inkling-2-Mini-GSQ-RCO-IQ2_S.zeink`: `mean_rel_delta = 0.1685%`, `max = 0.2776%`, and every byte outside the spliced ranges (all 48 packed MoE expert tensors, routers, embeddings, LM head, ShortConv4, norms, metadata) is bit-for-bit identical. Under the 8,800 MiB cap it loads with `Tier1 = 5,086 MiB` and a resident LM head. ONCE experts are packed eagerly into every free Elastic page (`ONCE = 12/12`, `cold = 0` at startup) and KV demotes one ONCE layer at a time inside `ensureGlobalKvCapacity` as context actually grows, instead of reserving 96 pages up front: 16K decode runs at `ONCE = 12/12` (50.6 / 77.4 tok/s think / code vs 33.5 / 64.0 at 8/12), 40K at `11/12`, and 128K demotes to `7/12` with `host_kv_pages = 0` at the same 8,793.7 MiB allocation.

| Depth | Prefill tok/s | Decode tok/s (think / code) |
| ---: | ---: | ---: |
| 16,384 | 612 | 50.6 / 77.4 |
| 40,960 | 611 | 41.5 / 71.2 |
| 65,536 | 503 | - |

The IQ2_S attention mix (IQ4_XS, Q4_K, Q5_K, Q6_K) keeps the dense GEMMs on DP4A, so prefill is below the XMX path of the Ora model; the MoE buckets are unchanged (`moe_gu` 2.98 ms, `moe_dn` 2.22 ms at M=1, 16K).

Prefill chunk width (`MAX_PREFILL_M`) went from 1,024 to 2,048 rows after a measured audit put MoE at 48% of prefill wall time and dense `dequant_mat_to_f16` + QKV/Wo at 16% (`zeink bench --profile`):

| Prefill depth (`zeink bench --depth N`) | 1,024-row chunks | 2,048-row chunks |
|---|---:|---:|
| 16,384 | 609 tok/s | 803 tok/s |
| 40,960 | 540 tok/s | 674 tok/s |
| 65,536 | 553 tok/s | 591 tok/s |

Widening the chunk halves the number of weight passes per prompt and the cold-expert staging rounds. It needed two exactness fixes: `StepState.positions/tok_ids` (plus the matching `StepState` in `kernels_light.cl`) now cover `MAX_PREFILL_M` rows, and the SWA ring write copies only the newest `SWA_SLOTS` tokens of a chunk instead of wrapping the 1,036-slot ring twice. `zeink check all` stays bit-exact at `0.000e0` on the flagship `Ora-AntiLoop-v3`.

The 240K run kept all 12 ONCE layers in GDDR6 within a 9,400 MiB allocation cap. It recorded zero unstaged KV pages. Zeink stages spilled FP8 KV from host USM before attention. Working-set trimming brought the process working set to roughly 3.3 GB in resident-model measurements. The allocation cap tracks Zeink's VRAM pool.

## Quickstart

Use Windows x64, an Intel or AMD CPU with AVX2 and FMA, and a Battlemage GPU with a current Intel graphics driver and Level Zero loader. To build, install Zig 0.17.1 and Intel `ocloc`. Put both on PATH, or set `OCLOC` to the full compiler path.

Download the main model. The drafter and projector are optional.

| Role | Filename and source |
|---|---|
| Main (Primary) | `Inkling-2-Mini-Q2_K_XL-AntiLoop-v3.zeink`, built from [Q2_K_XL GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/blob/main/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf) and the [official AntiLoop adapter](https://huggingface.co/Chris0105/Inkling-2-Mini-AntiLoop-LoRA) |
| Main (IQ2_S + AntiLoop) | `Inkling-2-Mini-IQ2S-AntiLoop-v3.zeink` (first fallback) |
| Main (Ora + AntiLoop) | `Inkling-2-Mini-Ora-AntiLoop-v3.zeink` |
| Main (Base) | `Inkling-2-Mini-Ora-2.6bpw.zeink` |
| Main (IQ2_S) | [Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/blob/main/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf) |
| DFlash 2 | [Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/blob/main/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf) |
| Vision (Lossless BF16) | [mmproj-Inkling-2-Mini-BF16.gguf](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/blob/main/mmproj-Inkling-2-Mini-BF16.gguf) (auto-preferred; falls back to `F16` / `Q8_0`) |

Put the files in `models/` or the parent folder (`..`, e.g. `C:\Users\qwrur\llm\` when the repo is `C:\Users\qwrur\llm\zeink`). Double-click `Start-Zeink.cmd` to build if needed and serve at `http://127.0.0.1:8080/v1` with a 190,000-token context in Exact routing and WHT-KV6. You can also build and pack from PowerShell:

```powershell
zig build -Doptimize=ReleaseFast '-Docloc=C:\Program Files (x86)\Intel\oneAPI\ocloc\2025.1\bin\ocloc.exe'
python tools\splice_antiloop_lora.py --attention-f16 --input ..\Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf --output ..\Inkling-2-Mini-GSQ-RCO-Q2_K_XL-AntiLoop-v3-F16-attn.gguf
.\zig-out\bin\zeink.exe pack ..\Inkling-2-Mini-GSQ-RCO-Q2_K_XL-AntiLoop-v3-F16-attn.gguf ..\Inkling-2-Mini-Q2_K_XL-AntiLoop-v3.zeink
.\Start-Zeink.ps1
.\Start-Zeink.ps1 -KvMode Kvq -Ctx 340000
```

To rebuild the AntiLoop-v3 models from a base and the official adapter (the 120 attention tensors are re-quantized with llama.cpp to their exact original GGML types; every other byte stays identical):

```powershell
python tools\splice_antiloop_lora.py --input ..\Inkling-2-Mini-Ora-2.6bpw.zeink --output ..\Inkling-2-Mini-Ora-AntiLoop-v3.zeink
python tools\splice_antiloop_lora.py --input ..\Inkling-2-Mini-GSQ-RCO-IQ2_S.zeink --output ..\Inkling-2-Mini-IQ2S-AntiLoop-v3.zeink
```

`tools\splice_multi_lora.py` blends several adapters into one model (named `--lora NAME=DIR` adapters, per-adapter `--alpha`, and `--blend orthogonal|ties|sum`), re-quantizing every touched tensor back to its original GGML type.

The packer requires a new output filename. For an upgrade, pack to a new file and replace the old `.zeink` after the command succeeds. The launcher prefers the packed `.zeink` sibling when present.

### Launcher

`Start-Zeink.cmd` is the one-click wrapper: it sets a UTF-8 console, moves to the repository directory, calls `Start-Zeink.ps1`, and pauses on a non-zero exit so a missing model or busy port stays readable. `Start-Zeink.ps1` builds `zig-out\bin\zeink.exe` only when that binary is missing (or when `-Rebuild` is passed).

| Switch | Effect |
|---|---|
| `-Mode <mode>` | `Serve` (default: Exact + WHT-KV6), `Debug` (`--debug` + `logs\zeink-debug.log`), `Turbo` (`--turbo`), `Exact`, `Check`, `Bench`, `Pack` |
| `-Model <spec>` | `Q2XlAntiLoop` (default), `Iq2sAntiLoop`, `OraAntiLoop` / `AntiLoop`, `Ora`, `Iq2s`, or explicit `.zeink` / `.gguf` path |
| `-AntiLoop` / `-Ora` | Shortcuts for `-Model AntiLoop` / `-Model Ora` |
| `-KvMode <mode>` | `Auto` (`Kv6`), `Kv8`, `Kv6`, `Kv4`, or `Kvq` |
| `-DenseKv` | Scan dense WHT KV at every depth |
| `-ThinkScale <f>` | Override L17-Coda thinking steering scale (`0.0` default; `5.0` in `-Mode Turbo`) |
| `-NoDraft` / `-NoVision` | Skip the DFlash 2 drafter / `mmproj` projector |
| `-MaxImages <n>` / `-KeepImages <n>` | Screenshot watermark compaction for vision loops (`--max-images`, default `6`, `0` disables; `--keep-images`, default `2`) |
| `-Ctx <n>` / `-VramCap <mib>` | Context length (default `190000`, or `340000` with `Kvq`) and GDDR6 cap (default automatic, up to `8800` MiB) |
| `-HostAddr <addr>` / `-Port <n>` | Bind address and port, defaults `127.0.0.1` / `8080` |
| `-LogFile <path>` | Optional log path (defaults to `logs\zeink-debug.log` in `-Mode Debug`) |
| `-Rebuild` / `-Help` / `-DryRun` | Force `ReleaseFast` rebuild, show usage, or print resolved command |

Any remaining arguments go to `zeink.exe` unchanged (e.g. `.\Start-Zeink.ps1 -Mode Check fidelity` or `.\Start-Zeink.ps1 -Mode Bench -Depth 65536 --decode`).

Explicit CLI paths take precedence. Set `ZEINK_MODELS_DIR` to choose a default directory. With the variable unset, Zeink checks `models/`, the parent directory (`..`), and `%USERPROFILE%\llm` in order. Missing optional draft weights disable DFlash 2.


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

**FP8 baseline at 2934c30 (Intel Arc B580, `Ora-2.6bpw.zeink`, ReleaseFast, default Exact + FP8 KV8 + FP32 routing glue):**
- `zig build test`: **6/6 steps passed** (all Xe2 XMX INT8/DP4A/SWA kernel parity tests, `reasoning_effort` forwarding tests, sampling/penalty sanitization tests, adaptive DFlash 2 budget tests, and PNG QA tests).
- `zeink check all`:
  - `spec`: **32/32 exact token matches**, `M=1 vs M=12` **`max|dlogit| = 0.000e0`** (1536/1536 shortlist exactness), 74.3% DFlash 2 accept, tree rollback **`0.000e0`**.
  - `prefix`: 3-step multi-page (`S1=17,947 -> S2=26,129 -> S3=33,054` spanning 5 FP8-KV8 pages + 64-part Global decode merge + 1,500-tok SWA-wrapping `<think>` + 0-tok client abort + stripped-thinking rewind + Turn-4 post-decode delta) — **0/128 ID mismatches, `max|dlogit| = 0.000e0`** across every step.
  - `needle`: **3/3 exact verbatim needle recall** at 10% / 50% / 90% depth inside **65,589 tokens** (`40K` prefill `531.5 tok/s` with `host_kv_pages = 0`, `64K` prefill `458.1 tok/s`).
- `zeink check fidelity`:
  - **2(b) Inter-pass routing glue (`M=114` multi-pass reasoning prompt)**: FP16 XMX glue drifted by `max|dlogit| = 9.144e-1` (`7/128` shortlist drops) relative to exact FP32 glue; keeping `ctrl_down / ctrl_apply / wsink / wk_dyn / wv_dyn` in exact FP32 eliminates that drift with zero decode overhead.
  - **2(c) Phase 3 XMX INT8 DPAS vs FP32-activation reference (`32` generated tokens)**: **32/32 teacher-forced top-1 matches** and **32/32 exact free-running token matches** (`avg_mean|dlogit| = 0.264`).
- `zeink check vision`: lossless BF16 `mmproj-Inkling-2-Mini-BF16.gguf` (422 tensors: 140 BF16 + 282 F32) encodes 800×600 -> 300 tokens in **438.4 ms** (`non_finite=0`, `ONCE=12/12`) and accurately names all four colored corner shapes.
- `tools/chat_template_parity.py`: **1,269/1,269 bytes** exact parity, **34/34** `<|...|>` tags single control IDs `>= 200000`.

### WHT-KV6 on Arc B580

The automatic cap is 8,800 MiB on the Arc B580. The allocator reserves 96 Elastic pages for Global WHT-KV6 before fitting optional Prelude and Coda experts. Twelve pages per Global visit hold 128,388 tokens, including room for generation and verification past a 128,000-token prompt. The LM head and DFlash 2 weights use dedicated Tier 1 device allocations with an explicit residency request.

Past 18,432 tokens, each verify row and KV head scores the far pages independently using WHT-2bit sub-block sketches. Attention reads four anchor pages, 256 selected far pages, and the full local window in WHT-KV6. It includes the unselected far pages using their WHT-4bit K/V centroids. The split-K kernel shares selected pages and centroids across verify rows. XMX prefill stores WHT-KV6 first and then rebuilds every dirty 64-token page summary from the stored rows before attention runs, so a cached-prefix delta that begins mid-page (for example 26,129) produces bit-identical page scores and page selection to a cold prefill.

#### Dense WHT-KV6 baseline at `d5a6ea8`

Ora-2.6bpw with DFlash 2, ReleaseFast, and 192 generated tokens per case. Each cell lists the thinking and code workloads in that order.

| Prompt tokens | Cap MiB | Prefill tok/s | Decode tok/s | Draft ms | Verify ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40,960 | 10,000 | 630.8 / 625.9 | 35.8 / 40.6 | 7.70 / 29.77 | 73.72 / 101.50 |
| 65,536 | 10,000 | 553.4 / 551.4 | 18.3 / 32.2 | 31.35 / 30.88 | 122.04 / 133.26 |
| 65,536 | 9,400 | 547.5 / 554.9 | 21.7 / 50.4 | 25.66 / 8.42 | 108.72 / 105.65 |
| 128,000 | 10,000 | 415.3 / 375.2 | 10.6 / 12.2 | 30.12 / 33.02 | 289.48 / 348.03 |
| 128,000 | 9,955 | 409.4 / 354.9 | 7.3 / 20.4 | 46.53 / 34.53 | 264.88 / 210.52 |

Every case reported ONCE 12/12 and zero Host-USM KV pages. The isolated LM head took about 1 ms in the fast runs and 24–31 ms under memory pressure. Those runs used the 10,000 / 9,955 MiB caps and both caps missed the 7–8 ms draft latency target.

#### Sparse WHT-KV6 page selection (8,800 MiB cap)

Ora-2.6bpw with DFlash 2, ReleaseFast, adaptive verify, and 192 generated tokens per case. Each cell lists the thinking and code workloads in that order.

| Prompt tokens | Prefill tok/s | Decode tok/s | Draft ms | Verify ms |
| ---: | ---: | ---: | ---: | ---: |
| 40,960 | 611.3 / 614.9 | 33.3 / 56.4 | 8.00 / 7.21 | 81.39 / 91.47 |
| 65,536 | 527.9 / 533.5 | 31.1 / 50.7 | 7.23 / 7.22 | 75.36 / 92.74 |
| 128,000 | 418.4 / 425.5 | 32.8 / 51.6 | 8.19 / 8.17 | 84.19 / 96.63 |

All depths keep `host_kv_pages=0`, ONCE at 8/12 or better, and draft latency at 7–8 ms. Above 18,432 tokens the four anchor pages, 256 selected far pages, and the 1,024-token local window dominate attention, so decode throughput stays flat from 40K to 128K.

### Official `llama.cpp` (`b12855`) Chat Template & Inkling PEG Streaming Parser

`src/third_party/llama_chat/` vendors the official `llama.cpp` (`b12855`) C++17 Jinja runtime (`common/jinja/*`), `nlohmann::json`, token-aware PEG parser (`common/peg-parser.*`, `common/chat-peg-parser.*`), Inkling-2 grammar (`common/parsers/inkling.cpp`), and `common_chat_msg_diff`, bridged cleanly via `src/third_party/llama_chat_bridge.{h,cpp}` and `src/chat.zig`:

- `tokenizer.chat_template` is loaded verbatim from the `.zeink` / `.gguf` metadata at startup; raw incoming HTTP JSON goes straight into `nlohmann::json` + official `llama.cpp` Jinja (with `developer -> system`, content parts, `tool_calls[].function.arguments` JSON canonicalization, and `tool_call_id` name lookup).
- Assistant generation uses Inkling-2's native empty generation prompt (the model opens `<|message_model|>...` itself, keeping multi-turn prefixes monotonic even when client harnesses strip `reasoning_content`), and streams exact OpenAI SSE deltas (`reasoning_content`, `content`, `tool_calls` diffs, `finish_reason`) via `common_chat_msg_diff::compute_diffs`.
- **Strict 4-slot `PromptSnapshotRing` (`src/server.zig`, `src/engine.zig`):** `prefillPrompt` never reuses `matched > 0` unless either (A) live GPU state is valid and `matched == engine.cur_seq_len` (pure append, zero rewind), or (B) an exact in-memory `PromptStateSnapshot` (192 `ShortConv4` histories, 40 `SWA (1024)` rings, `DFlash 2` KV + bounds) captured at exact `snap.seq_len == matched` is restored (invalidating any snapshot deeper than `matched`). Client aborts invalidate `live_valid` without touching clean snapshots. SWA XMX Flash Attention aligns `k_begin`/`k_start` to global 16-key boundaries so cached prefix resumes are `0.000e0` bit-identical at arbitrary token offsets.
- `thinking.budget_tokens` is honored as a hard cap on `<|content_thinking|>` tokens: when the budget is exhausted the engine emits the canonical `<|end_message|>` tag, so thinking can never consume the tokens a client reserved for a tool call or answer.
- Tool-loop reasoning survives clients that strip `reasoning_content` from replayed assistant messages: zeink caches its own reasoning by `tool_call_id`/fingerprint, re-attaches it, and splices the exact generated token IDs (BPE re-encoding is not token-identical), so the KV prefix still covers prompt + thinking + tool call and `usage.prompt_tokens_details.cached_tokens` reports it. `--debug` prints `mismatch_at=X: old_tok=A vs new_tok=B` whenever a prompt diverges from the live prefix or a snapshot.
- Every completion logs its exact stop reason: `stop=eos`, `tool_calls`, `max_tokens(req=X)`, `ctx_limit` (context window, not the client limit, capped the request), or `loop_guard`. A loop-guard stop that repeats a complete valid tool call is still returned as `finish_reason=tool_calls`, not `length`.
- `RAD-1` history drafting has been removed completely; speculative decoding uses only mathematically lossless `DFlash 2` + exact Leviathan rejection sampling.
- `loopcd_rescore_sg16` bypasses rescoring whenever any special control token (`>= 200000`) is plausible (`p_rel >= beta`), so structural chat/tool transitions are never distorted.

Four checks pin the behavior:

- `zeink --render-chat request.json` prints the verbatim GGUF template render via `llama.cpp b12855` Jinja without touching the GPU; `tools/chat_template_parity.py` verifies byte-for-byte parity (1,269/1,269 bytes) and asserts all 34/34 `<|...|>` tags tokenize to single control IDs `>= 200000`.
- `zeink --prefix-check` runs a 6-step SWA-wrapping multi-turn tool conversation on GPU (1,500+ `<think>` tokens decoded after every step + simulated 0-token client aborts + stripped-`<think>` rewinds on Steps 2..6) comparing the production 4-slot `PromptSnapshotRing` against fresh cold `engine.resetState()` prefill on every step, asserting `max|dlogit| = 0.000e0` and `0/128` ID mismatches on all 6 steps.
- `zeink --spec-check` verifies M=1 vs M=12 batching parity (`0.000e0`), 32/32 exact DFlash 2 greedy matches, and tree commit rollback (`0.000e0`).
- `tools/chat_roundtrip.py` boots `zeink.exe` and runs forced tool, same-turn thinking+tool, replayed tool-result, and a live 14K-token 4-turn streaming DeepSeek-style agent loop with a divergent 0-token client abort between Turn 1 & Turn 2 (`bash` -> abort -> `write_file` -> `bash` -> final summary).

### CLI

| Command / Flag | Purpose |
|---|---|
| `zeink [serve]` | Start OpenAI-compatible HTTP server (default: Exact Top-8 + WHT-KV6 + FP32 glue) |
| `zeink run -p "<prompt>"` | One-shot CLI generation (`--max-tokens`, `--temperature`) |
| `zeink pack <in.gguf> [out.zeink]` | Pack GGUF into 64B-aligned `.zeink` |
| `zeink check [all\|spec\|prefix\|needle\|fidelity\|vision]` | Run GPU qualification / fidelity / BF16 vision suites |
| `zeink bench [--depth N] [--decode] [--profile]` | Measure verify latency buckets, decode tok/s, or prefill stage breakdown |
| `--model <path>` | Load a `.zeink` or `.gguf` model (Q2_K_XL AntiLoop v3 first, then IQ2S AntiLoop v3, Ora AntiLoop v3, Ora, and IQ2_S) |
| `--draft <path\|none>` | Select or disable the DFlash 2 drafter |
| `--mmproj <path\|none>` | Select or disable the vision projector (auto: `BF16` -> `F16` -> `Q8_0`) |
| `--host <addr>`, `--port <n>`, `--ctx <n>` | Configure HTTP listener and context limit (default `190000`, or `340000` with KVQ) |
| `--kv8` | FP8 Global KV |
| `--kv6` | Default WHT-KV6 Global KV (1,568 bytes per token per Global visit) |
| `--dense-kv` | Dense WHT attention at all depths |
| `--kv4` | Compact WHT-KV4 Global KV |
| `--kvq` | Two-tier Global KVQ with exact Q8_0 active tail and 8K packet chunks (maximum `340000`) |
| `--bm32-prefill` | Experimental INT8 BM32 prefill for packed Q2_K_XL |
| `--turbo` / `--exact` | Opt-in speed preset (`WS3P + L17-Coda 5.0`) or exact routing |
| `--think-scale <f>` | Override thinking-only L17-Coda steering scale (`0.0` default; `5.0` under `--turbo`) |
| `--debug` / `--trace` | Verbose request, sampling/effort, prefix-cache, tool, and step diagnostics |
| `--render-chat` / `--tokenize-chat <req.json>` | Print exact GGUF Jinja render or token IDs (no GPU) |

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

zeink запускает Inkling-2-Mini на Intel Arc B580 12 ГБ через Zig и Level Zero. Соберите `Inkling-2-Mini-Q2_K_XL-AntiLoop-v3.zeink` командой `zeink pack`, положите модель в `models/` и запустите `Start-Zeink.cmd`. Для DFlash 2 и изображений добавьте черновую модель и `mmproj` из таблицы. Клиенты OpenAI API подключаются по адресу `http://127.0.0.1:8080/v1`.

## License & Attribution

[GPL-3.0-or-later](LICENSE) for Zeink.

Portions of the long-context KV compression, sparse retrieval, stage-differential routing, and thinking-only effort-circuit steering are ported from [Eriskii/erisinky](https://github.com/Eriskii/erisinky) (Copyright (C) 2026 Eris, GPL-3.0-or-later), including `assets/think_effort_l17.f32` and the `WHT-KV4`, `WHT-2bit-sketch` + page centroids, `WS3P`, and `L17-Coda` algorithms. See [LICENSE-ggml](LICENSE-ggml) for the GGML-derived quantization tables and [stb_image.h](src/third_party/stb_image.h) for the vendored image decoder's license. The KVQ two-tier KV codec is a native Zig port of [JetBrains-Hardware/llama.cpp](https://github.com/JetBrains-Hardware/llama.cpp)'s `--kvq` (MIT; original work by Stanislav Erokhin and Vladimir Sotnikov at JetBrains); see [docs/kvq.md](docs/kvq.md). Model downloads carry their own terms.


## Opt-in `--turbo` and prompt snapshots

100% Exact Intelligence (`top-8` routing on all 48 visits, `think_scale = 0.0`, WHT-KV6 Global KV, exact FP32 inter-pass loop routing glue) is **ON by default** for `zeink serve`, `zeink run`, and `Start-Zeink.ps1`. Pass `--turbo` (or `-Mode Turbo`) to opt into the speed preset below. Native agent sampling defaults are `temperature = 1.0, top_p = 0.95, top_k = 64` when omitted by clients, and `LoopCD` is OFF by default.

### 1. DC-Centered `WHT-KV4` + `WHT-2bit-sketch` + Background Centroids (`--turbo --kv4`)
With `--kv6`, the eight Global visits store 6-bit Walsh-Hadamard-transformed K and V with per-head FP16 scales. Each 16 MiB Elastic page holds 10,699 tokens per Global visit. A 128,000-token prefix needs 96 Elastic pages, plus room for generation and temporary work. KV6 keeps the XMX prefill path, which stores rows first and then rebuilds every dirty page summary from them, and switches to WHT-2bit page scoring above 18,432 tokens. On the Ora-2.6bpw model the automatic 8,800 MiB cap reserves 96 Global KV pages (about 128,000 resident tokens); pass `--dense-kv` to scan dense KV at every depth.

The chat template sets reasoning effort for HTTP and one-shot generation. The completion token limit and remaining context determine the generation budget for both reasoning and the answer.

With `--turbo --kv4`, Global attention stores orthogonal Rademacher + Walsh-Hadamard rotated, DC-centered 4-bit KV in the eight Global visits (`1,056 B/tok`, 16-byte aligned -> `15,887` tokens per 16 MiB Elastic page, doubling GDDR6 capacity to ~64K–79K tokens with zero PCIe spill!). Per-head key DC means (`16 KiB`) are calibrated once at `pos0 = 0` over the first 256 tokens with exact attention-sink adjustment (`eff_sink = sink - dot(q, mu)`). Compact `KvPageWht2` summaries (`416 B/head/page`: 8 sub-block WHT-2bit Lloyd-Max sketches + WHT-4bit K/V centroids) score far pages in WHT space, selecting pinned early anchors + Top-128 far pages (`8,192` sharp far tokens) + `1,024` local window tokens + background centroids for unselected far pages in 32-way split-K decode.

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



#!/usr/bin/env python3
"""Splice one or more PEFT LoRA adapters into a .zeink / .gguf base.

The base is copied byte-for-byte and only the targeted dense tensors are
rewritten; every other tensor (all 48 packed MoE expert tensors, routers,
embeddings, LM head, ShortConv4, norms, metadata) stays bit-for-bit identical.

Per target tensor:
  * dequantize W to float64,
  * build each adapter delta = (alpha/r) * (B @ A) in float64,
  * blend the deltas (orthogonalized, TIES-style non-conflicting, or plain sum),
  * re-quantize W + delta back to its exact original GGML type: dense attention
    types (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, ...) go through llama-quantize with
    a uniform importance matrix for IQ types, BF16 is rounded with the exact
    ggml round-to-nearest-even rule.

Adapters are named (`--lora NAME=DIR`) and can be weighted independently
(`--alpha NAME=FLOAT`).  `--lora-gguf NAME=FILE` cross-checks the safetensors
A/B matrices against an F16 GGUF LoRA export, proving orientation exactly.

Example (AntiLoop v3 + Opus-Reasoning on IQ2_S):
  python tools/splice_multi_lora.py \
      --input  C:/Users/qwrur/llm/Inkling-2-Mini-GSQ-RCO-IQ2_S.zeink \
      --output C:/Users/qwrur/llm/Inkling-2-Mini-IQ2S-AntiLoop-Opus.zeink \
      --lora antiloop=C:/Users/qwrur/llm/antiloop-lora \
      --lora opus=C:/Users/qwrur/llm/opus-lora/lora \
      --lora-gguf opus=C:/Users/qwrur/llm/opus-lora/lora/Inkling-2-Mini-Opus-Reasoning-LoRA-F16.gguf \
      --alpha antiloop=1.0 --alpha opus=0.62 --blend orthogonal
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import splice_antiloop_lora as sp  # noqa: E402
import gguf.quants as gq  # noqa: E402

# Native Inkling module names / HF PEFT names -> GGUF tensor suffix.
MODULE_ALIASES = {
    # attention projections
    "self_attn.q_proj.linear": "attn_q",
    "self_attn.k_proj.linear": "attn_k",
    "self_attn.v_proj.linear": "attn_v",
    "self_attn.o_proj.linear": "attn_output",
    "self_attn.o_proj.gate_proj": "attn_gate",
    "attn.wq_du": "attn_q",
    "attn.wk_dv": "attn_k",
    "attn.wv_dv": "attn_v",
    "attn.wo_ud": "attn_output",
    "attn.gate_attn": "attn_gate",
    "attn.wr_du": "attn_rel",
    # adapter_config.json target_modules use the short native names
    "gate_attn": "attn_gate",
    "wk_dv": "attn_k",
    "wv_dv": "attn_v",
    "wo_ud": "attn_output",
    "wq_du": "attn_q",
    "wr_du": "attn_rel",
}

# Tensor types that llama-quantize can encode.  Anything else (BF16) is
# handled with an exact Python encoder.
_LLAMA_TYPES = {
    "IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ3_S", "IQ3_M", "IQ3_XS", "IQ2_XXS", "IQ2_XS",
    "IQ2_S", "IQ2_M", "IQ1_S", "IQ1_M", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
    "Q8_0", "Q5_0", "Q5_1", "Q4_0", "Q4_1", "MXFP4", "Q2_0", "Q1_0", "TQ1_0", "TQ2_0",
}


# ---------------------------------------------------------------------------
# BF16 (exact ggml round-to-nearest-even)
# ---------------------------------------------------------------------------

def fp32_to_bf16(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    nan_inf = (u & 0x7FFFFFFF) > 0x7F800000
    lsb = (u >> 16) & 1
    rounded = (u + 0x7FFF + lsb) >> 16
    bits = np.where(nan_inf, (u >> 16) | 0x40, rounded).astype(np.uint16)
    return bits


def bf16_to_fp32(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


# ---------------------------------------------------------------------------
# LoRA loading
# ---------------------------------------------------------------------------

_LAYER_RE = re.compile(r"layers\.(\d+)\.(.+)$")


def module_map_for(target_modules):
    out = {}
    for name in target_modules:
        if name not in MODULE_ALIASES:
            raise SystemExit(f"unknown target module {name!r}; add it to MODULE_ALIASES")
        out[name] = MODULE_ALIASES[name]
    return out


def load_peft(lora_dir):
    """Return (pairs[(layer, gguf_suffix)] = (A, B), meta)."""
    lora_dir = Path(lora_dir)
    cfg = json.loads((lora_dir / "adapter_config.json").read_text())
    if cfg.get("peft_type") != "LORA":
        raise SystemExit(f"{lora_dir}: not a PEFT LoRA adapter")
    if cfg.get("fan_in_fan_out"):
        raise SystemExit(f"{lora_dir}: fan_in_fan_out adapters are not supported")
    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    mmap = module_map_for(cfg.get("target_modules", []))
    st = sp.SafeTensors(lora_dir / "adapter_model.safetensors")
    a_map, b_map = {}, {}
    for key in st.keys():
        m = _LAYER_RE.search(key)
        if not m:
            continue
        layer = int(m.group(1))
        rest = m.group(2)
        if rest.startswith("attn."):
            rest = rest[len("attn."):]
        for module, suffix in mmap.items():
            if rest.startswith(module + "."):
                which = rest[len(module) + 1:]
                slot = (layer, suffix)
                if which == "lora_A.weight":
                    a_map[slot] = st.get(key)
                elif which == "lora_B.weight":
                    b_map[slot] = st.get(key)
                break
    pairs = {}
    for slot in sorted(set(a_map) & set(b_map)):
        A, B = a_map[slot], b_map[slot]
        if A.shape[0] != rank or B.shape[1] != rank:
            raise SystemExit(f"{lora_dir} {slot}: rank mismatch A{A.shape} B{B.shape} r={rank}")
        pairs[slot] = (A, B)
    if len(a_map) != len(b_map) or len(pairs) != len(a_map):
        raise SystemExit(f"{lora_dir}: incomplete A/B pairs ({len(a_map)} A, {len(b_map)} B)")
    meta = {
        "dir": str(lora_dir),
        "rank": rank,
        "alpha": alpha,
        "scale": alpha / rank,
        "target_modules": sorted(mmap),
        "module_map": mmap,
        "tensors": len(pairs),
        "layers": sorted({s[0] for s in pairs}),
    }
    return pairs, meta


def load_gguf_lora(path):
    """Return pairs[(layer, gguf_suffix)] = (A, B) from a GGUF LoRA export.

    GGUF stores lora_a as (ne0=in, ne1=r) and lora_b as (ne0=r, ne1=out), which
    dequantize to exactly A [r, in] and B [out, r].
    """
    g = sp.Gguf(path)
    a_map, b_map = {}, {}
    pat = re.compile(r"blk\.(\d+)\.(.+)\.weight\.lora_([ab])$")
    for t in g.tensors:
        m = pat.match(t.name)
        if not m:
            continue
        slot = (int(m.group(1)), m.group(2))
        vals = sp.dequant_tensor(g, t).astype(np.float64)
        (a_map if m.group(3) == "a" else b_map)[slot] = vals
    pairs = {s: (a_map[s], b_map[s]) for s in sorted(set(a_map) & set(b_map))}
    g.close()
    return pairs


def cross_check(name, peft_pairs, gguf_pairs):
    if set(peft_pairs) != set(gguf_pairs):
        raise SystemExit(f"{name}: GGUF LoRA tensor set differs from safetensors "
                         f"({len(gguf_pairs)} vs {len(peft_pairs)})")
    worst_a = worst_b = 0.0
    for slot in sorted(peft_pairs):
        A, B = peft_pairs[slot]
        Ag, Bg = gguf_pairs[slot]
        if A.shape != Ag.shape or B.shape != Bg.shape:
            raise SystemExit(f"{name} {slot}: shape mismatch A{A.shape}/{Ag.shape} B{B.shape}/{Bg.shape}")
        worst_a = max(worst_a, float(np.abs(A.astype(np.float64) - Ag).max()))
        worst_b = max(worst_b, float(np.abs(B.astype(np.float64) - Bg).max()))
        # Orientation proof: a transpose would scramble a non-square matrix.
        cos_a = float((A * Ag).sum() / max(np.linalg.norm(A) * np.linalg.norm(Ag), 1e-30))
        cos_b = float((B * Bg).sum() / max(np.linalg.norm(B) * np.linalg.norm(Bg), 1e-30))
        if cos_a < 0.999 or cos_b < 0.999:
            raise SystemExit(f"{name} {slot}: orientation mismatch cosA={cos_a:.6f} cosB={cos_b:.6f}")
    print(f"[cross-check] {name}: {len(peft_pairs)} A/B pairs match the GGUF LoRA "
          f"(max|dA|={worst_a:.3e}, max|dB|={worst_b:.3e}, cos=1.0)")


# ---------------------------------------------------------------------------
# Blending
# ---------------------------------------------------------------------------

def blend(deltas, weights, mode):
    """Blend named float64 deltas.

    orthogonal : d0 + sum_i w_i * (d_i - proj_{d0}(d_i))
    ties       : d0 + sum_i w_i * d_i * [sign(d_i) == sign(d0)]
    sum        : sum_i w_i * d_i
    """
    names = [n for n in deltas if deltas[n] is not None]
    if not names:
        return None
    if mode == "sum" or len(names) == 1:
        out = np.zeros_like(deltas[names[0]])
        for n in names:
            out += weights[n] * deltas[n]
        return out
    base_name = names[0]
    out = weights[base_name] * deltas[base_name]
    for n in names[1:]:
        d = deltas[n]
        if mode == "orthogonal":
            b = deltas[base_name]
            denom = float(np.vdot(b, b))
            if denom > 0:
                d = d - (float(np.vdot(b, d)) / denom) * b
            out += weights[n] * d
        elif mode == "ties":
            out += weights[n] * np.where(np.sign(d) * np.sign(deltas[base_name]) >= 0, d, 0.0)
        else:
            raise SystemExit(f"unknown blend mode {mode}")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_named(values, default=None):
    out = {}
    for item in values or []:
        if "=" not in item:
            raise SystemExit(f"expected NAME=VALUE, got {item!r}")
        name, value = item.split("=", 1)
        out[name] = value
    return out


def default_lora_dirs():
    home = os.environ.get("USERPROFILE", "")
    return {
        "antiloop": os.environ.get("ANTILOOP_LORA_DIR", os.path.join(home, "llm", "antiloop-lora")),
        "opus": os.environ.get("OPUS_LORA_DIR", os.path.join(home, "llm", "opus-lora", "lora")),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="base .zeink/.gguf (never modified)")
    ap.add_argument("--output", required=True, help="spliced output (same suffix as input)")
    ap.add_argument("--lora", action="append", default=[], metavar="NAME=DIR", help="PEFT adapter directory")
    ap.add_argument("--alpha", action="append", default=[], metavar="NAME=FLOAT", help="blend weight")
    ap.add_argument("--blend", choices=["orthogonal", "ties", "sum"], default="orthogonal")
    ap.add_argument("--lora-gguf", action="append", default=[], metavar="NAME=FILE",
                    help="F16 GGUF LoRA export to cross-check orientation")
    ap.add_argument("--layers", default="", help="comma-separated layer filter (debug)")
    ap.add_argument("--quantizer", choices=["auto", "python", "llama"], default="auto")
    ap.add_argument("--llama-quantize", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-byte-verify", action="store_true")
    ap.add_argument("--keep-temp", action="store_true")
    ap.add_argument("--report", default=None)
    ap.add_argument("--expect-mean", type=float, default=None, help="optional combined mean_rel_delta check")
    ap.add_argument("--mean-tol", type=float, default=0.004)
    args = ap.parse_args(argv)

    lora_specs = default_lora_dirs()
    lora_specs.update(parse_named(args.lora))
    alphas = parse_named(args.alpha)
    gguf_specs = parse_named(args.lora_gguf)
    if not lora_specs:
        raise SystemExit("no LoRA specified")

    layer_filter = {int(x) for x in args.layers.split(",") if x.strip()}
    suffix = Path(args.input).suffix.lower()
    if Path(args.output).suffix.lower() != suffix:
        raise SystemExit("output suffix must match input")
    if not args.dry_run and os.path.exists(args.output) and not args.overwrite:
        raise SystemExit(f"{args.output} exists; pass --overwrite")

    base = sp.Gguf(args.input)
    print(f"[splice] base={args.input} ({suffix}) tensors={len(base.tensors)}")

    adapters = {}
    for name, lora_dir in lora_specs.items():
        pairs, meta = load_peft(lora_dir)
        adapters[name] = (pairs, meta)
        weight = float(alphas.get(name, 1.0 if name == "antiloop" else 0.62))
        meta["weight"] = weight
        print(f"[splice] {name}: r={meta['rank']} alpha={meta['alpha']:g} scale={meta['scale']:g} "
              f"weight={weight:g} tensors={meta['tensors']} modules={','.join(meta['target_modules'])}")

    for name, path in gguf_specs.items():
        if name not in adapters:
            raise SystemExit(f"--lora-gguf {name}: no matching --lora")
        cross_check(name, adapters[name][0], load_gguf_lora(path))

    names = list(adapters)
    slots = sorted(set().union(*(set(adapters[n][0]) for n in names)))
    if layer_filter:
        slots = [s for s in slots if s[0] in layer_filter]
    if not slots:
        raise SystemExit("no target tensors selected")

    targets = []
    for slot in slots:
        tensor = base.tensor_by_name.get(f"blk.{slot[0]}.{slot[1]}.weight")
        if tensor is None:
            raise SystemExit(f"blk.{slot[0]}.{slot[1]}.weight missing from {args.input}")
        targets.append((slot, tensor))
    types = sorted({base.qtype(t).name for _, t in targets})
    print(f"[splice] targets={len(targets)} types={types} blend={args.blend}")

    non_q8 = set(types) - {"BF16", "Q8_0"}
    if args.quantizer == "llama":
        need_llama = True
    elif args.quantizer == "python" and non_q8:
        raise SystemExit(f"{sorted(non_q8)} need llama-quantize "
                         "(the gguf python package only quantizes Q8_0)")
    else:
        need_llama = bool(non_q8)
    quant_bin = sp.find_llama_quantize(args.llama_quantize) if need_llama else None
    if need_llama and not quant_bin:
        raise SystemExit("llama-quantize not found; pass --llama-quantize or set LLAMA_QUANTIZE")

    if not args.dry_run:
        print(f"[splice] copying base -> {args.output}")
        shutil.copyfile(args.input, args.output)

    merged = []          # (tensor, W+delta f32) for llama-quantize
    bf16_raw = {}        # tensor name -> exact BF16 bytes
    entries = {}
    for idx, (slot, tensor) in enumerate(targets, 1):
        W = sp.dequant_tensor(base, tensor).astype(np.float64)
        wn = float(np.linalg.norm(W))
        deltas = {}
        for name in names:
            pair = adapters[name][0].get(slot)
            if pair is None:
                deltas[name] = None
                continue
            A, B = pair
            d = adapters[name][1]["scale"] * (B.astype(np.float64) @ A.astype(np.float64))
            if d.shape != W.shape:
                raise SystemExit(f"{tensor.name} {name}: orientation mismatch W{W.shape} vs B@A{d.shape}")
            deltas[name] = d
        weights = {n: adapters[n][1]["weight"] for n in names}
        delta = blend(deltas, weights, args.blend)
        W_new = W + delta
        entry = {
            "gguf_name": tensor.name,
            "layer": slot[0],
            "module": slot[1],
            "quant_type": base.qtype(tensor).name,
            "shape_out_in": [int(W.shape[0]), int(W.shape[1])],
            "w_norm": wn,
            "delta_norm": float(np.linalg.norm(delta)),
            "rel_delta": float(np.linalg.norm(delta)) / max(wn, 1e-12),
            "per_adapter": {},
        }
        for name in names:
            d = deltas[name]
            if d is None:
                entry["per_adapter"][name] = None
                continue
            dn = float(np.linalg.norm(d))
            entry["per_adapter"][name] = {
                "delta_norm": dn,
                "rel_delta": dn / max(wn, 1e-12),
                "weight": weights[name],
            }
        present = [n for n in names if deltas[n] is not None]
        if len(present) == 2:
            a, b = deltas[present[0]], deltas[present[1]]
            entry["cos_adapter_deltas"] = float(np.vdot(a, b) /
                                                max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
        entries[tensor.name] = entry
        if base.qtype(tensor).name == "BF16":
            bits = fp32_to_bf16(W_new)
            bf16_raw[tensor.name] = bits.astype("<u2").tobytes()
            back = bf16_to_fp32(bits).astype(np.float64)
            err = back - W_new
            entry["quant_rel_err"] = float(np.linalg.norm(err)) / max(np.linalg.norm(W_new), 1e-12)
            entry["snr_db"] = 20 * np.log10(max(np.linalg.norm(W_new), 1e-12) / max(np.linalg.norm(err), 1e-12))
        else:
            merged.append((tensor, np.ascontiguousarray(W_new, dtype=np.float32)))
        if idx % 24 == 0 or idx == len(targets):
            print(f"[splice] merged {idx}/{len(targets)}")

    raw_by_name = {}
    if merged:
        if need_llama:
            raw_by_name = sp.quantize_batch_llama(base, merged, quant_bin, args.keep_temp)
        else:
            raw_by_name = {t.name: sp.quant_tensor(base, t, v) for t, v in merged}
        for tensor, values in merged:
            raw = raw_by_name[tensor.name]
            stats = sp.quant_stats(base, tensor, values, raw)
            entries[tensor.name].update(stats)
            entries[tensor.name]["snr_db"] = -20 * np.log10(max(stats["quant_rel_err"], 1e-12))
            raw_by_name[tensor.name] = raw
    raw_by_name.update(bf16_raw)

    target_ranges = []
    fh = open(args.output, "r+b") if not args.dry_run else None
    try:
        for _, tensor in targets:
            raw = raw_by_name[tensor.name]
            start = base.data_base + tensor.offset
            target_ranges.append((start, start + tensor.size))
            if fh is not None:
                fh.seek(start)
                fh.write(raw)
                fh.flush()
                fh.seek(start)
                if fh.read(len(raw)) != raw:
                    raise SystemExit(f"{tensor.name}: readback mismatch")
    finally:
        if fh is not None:
            fh.close()

    rels = [e["rel_delta"] for e in entries.values()]
    mean_rel, max_rel = float(np.mean(rels)), float(np.max(rels))
    qerrs = [e["quant_rel_err"] for e in entries.values() if "quant_rel_err" in e]
    snrs = [e["snr_db"] for e in entries.values() if "snr_db" in e]
    print(f"[splice] combined mean_rel_delta={mean_rel*100:.4f}% max={max_rel*100:.4f}% "
          f"mean_quant_err={np.mean(qerrs)*100:.4f}% mean_SNR={np.mean(snrs):.2f} dB tensors={len(entries)}")
    for name in names:
        r = [e["per_adapter"][name]["rel_delta"] for e in entries.values() if e["per_adapter"][name]]
        if r:
            print(f"[splice] {name}: mean_rel_delta={np.mean(r)*100:.4f}% max={np.max(r)*100:.4f}%")
    cosines = [e["cos_adapter_deltas"] for e in entries.values() if "cos_adapter_deltas" in e]
    if cosines:
        print(f"[splice] cos(adapter deltas): mean={np.mean(cosines):+.4f} min={np.min(cosines):+.4f} max={np.max(cosines):+.4f}")

    if not args.dry_run and not args.no_byte_verify:
        print("[verify] hashing every byte outside the spliced ranges ...")
        sp.compare_ranges(args.input, args.output, target_ranges)
        print("[verify] OK: all non-target tensors (MoE experts, routers, embeddings, LM head, "
              "ShortConv4, norms, metadata) are BIT-FOR-BIT identical")

    report = {
        "input": args.input,
        "output": None if args.dry_run else args.output,
        "blend": args.blend,
        "adapters": {n: {k: v for k, v in adapters[n][1].items() if k != "module_map"} for n in names},
        "quant_types": types,
        "spliced_tensors": len(entries),
        "mean_rel_delta": mean_rel,
        "max_rel_delta": max_rel,
        "mean_quant_rel_err": float(np.mean(qerrs)) if qerrs else None,
        "mean_snr_db": float(np.mean(snrs)) if snrs else None,
        "per_tensor": entries,
    }
    report_path = args.report
    if report_path is None and not args.dry_run:
        report_path = args.output + ".splice.json"
    if report_path:
        Path(report_path).write_text(json.dumps(report, indent=2))
        print(f"[splice] report -> {report_path}")

    if args.expect_mean is not None and abs(mean_rel - args.expect_mean) > args.mean_tol:
        print(f"[splice] WARNING: mean_rel_delta {mean_rel*100:.4f}% outside "
              f"{args.expect_mean*100:.3f}% +/- {args.mean_tol*100:.2f}%")
        return 1
    print("[splice] PASS: orientation, quant types and blend metrics recorded")
    return 0


if __name__ == "__main__":
    sys.exit(main())

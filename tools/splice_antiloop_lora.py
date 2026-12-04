#!/usr/bin/env python3
"""Splice the official AntiLoop v3 LoRA into an Inkling-2-Mini base.

The 34 MB PEFT adapter (Chris0105/Inkling-2-Mini-AntiLoop-LoRA, r=32,
lora_alpha=32, native scale 1.0) only touches the 120 attention linears
(24 layers x q/k/v/o/gate).  This tool dequantizes exactly those tensors to
float64, adds `scale * (B @ A)`, re-quantizes each one back to its original
GGML type, and patches the bytes in place inside a copy of the base file.
Use `--attention-f16` to keep updates that low-bit requantization can erase.
It rewrites the GGUF offsets and preserves non-target tensor payloads.

When the base is a `.zeink` container, every other tensor -- including all
48 packed MoE expert tensors -- is left BIT-FOR-BIT identical: the file is a
plain byte copy with only the 120 dense attention ranges rewritten (same
quant type, same shape => same byte length => same offsets).

HF / GGUF mapping (from the official merge_and_splice.py):
    self_attn.q_proj.linear      -> blk.N.attn_q.weight
    self_attn.k_proj.linear      -> blk.N.attn_k.weight
    self_attn.v_proj.linear      -> blk.N.attn_v.weight
    self_attn.o_proj.linear      -> blk.N.attn_output.weight
    self_attn.o_proj.gate_proj   -> blk.N.attn_gate.weight

GGUF stores a linear weight with ne0 = in_features and ne1 = out_features
(row-major, one output row at a time), i.e. exactly torch's [out, in] layout.
PEFT A is [r, in] and B is [out, r], so `B @ A` is [out, in] and the shape
assertion below is a hard, per-tensor transpose check (none of the five
shapes is square).

Usage:
  python tools/splice_antiloop_lora.py \
      --lora-dir C:/Users/qwrur/llm/antiloop-lora \
      --input  C:/Users/qwrur/llm/Inkling-2-Mini-Ora-2.6bpw.zeink \
      --output C:/Users/qwrur/llm/Inkling-2-Mini-Ora-AntiLoop-v3.zeink
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    import gguf.quants as gq
except ImportError as exc:  # pragma: no cover
    raise SystemExit("requires the `gguf` python package (pip install gguf)") from exc

# ---------------------------------------------------------------------------
# GGUF container
# ---------------------------------------------------------------------------

_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

# .zeink packed expert types -> native GGML type (see src/gguf.zig).
_CUSTOM_TO_NATIVE = {
    100: 42,  # z_dn_q2_0     -> q2_0
    101: 20,  # z_dn_iq4_nl   -> iq4_nl
    102: 22,  # z_gu_iq2_s    -> iq2_s
    103: 16,  # z_gu_iq2_xxs  -> iq2_xxs
    104: 17,  # z_gu_iq2_xs   -> iq2_xs
    105: 19,  # z_gu_iq1_s    -> iq1_s
    106: 29,  # z_gu_iq1_m    -> iq1_m
    107: 40,  # z_dn_nvfp4    -> nvfp4
}

# Native types unknown to the installed gguf package (only needed for sizes).
_EXTRA_BLOCK = {
    40: (32, 36),   # nvfp4
    42: (64, 18),   # q2_0
}
_EXTRA_NAMES = {40: "NVFP4", 42: "Q2_0"}


class Tensor:
    __slots__ = ("name", "dims", "raw_type", "offset", "size")

    def __init__(self, name, dims, raw_type, offset):
        self.name = name
        self.dims = dims
        self.raw_type = raw_type
        self.offset = offset
        self.size = 0

    @property
    def cols(self):
        return self.dims[0]

    @property
    def rows(self):
        r = 1
        for d in self.dims[1:]:
            r *= d
        return r


class Gguf:
    def __init__(self, path, alignment=None):
        self.path = str(path)
        self.kvs = {}
        self.tensors = []
        self.tensor_by_name = {}
        # mmap: the base is ~8.4 GB and only 120 dense ranges are touched.
        self._fh = open(self.path, "rb")
        data = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.data = data
        if data[:4] != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        pos = 4
        (version,) = struct.unpack_from("<I", data, pos)
        pos += 4
        n_tensors, n_kv = struct.unpack_from("<QQ", data, pos)
        pos += 16

        def rstr():
            nonlocal pos
            (n,) = struct.unpack_from("<Q", data, pos)
            pos += 8
            s = data[pos : pos + n]
            pos += n
            return s

        for _ in range(n_kv):
            key = rstr().decode()
            (vtype,) = struct.unpack_from("<I", data, pos)
            pos += 4
            if vtype == 8:
                value = rstr()
            elif vtype == 9:
                (etype,) = struct.unpack_from("<I", data, pos)
                pos += 4
                (count,) = struct.unpack_from("<Q", data, pos)
                pos += 8
                if etype == 8:
                    value = [rstr() for _ in range(count)]
                else:
                    size = _SCALAR_SIZES[etype] * count
                    value = data[pos : pos + size]
                    pos += size
            else:
                size = _SCALAR_SIZES[vtype]
                value = data[pos : pos + size]
                pos += size
            self.kvs[key] = value
        self.kv_end = pos

        for _ in range(n_tensors):
            name = rstr().decode()
            (nd,) = struct.unpack_from("<I", data, pos)
            pos += 4
            dims = struct.unpack_from("<" + "Q" * nd, data, pos)
            pos += 8 * nd
            raw_type, offset = struct.unpack_from("<IQ", data, pos)
            pos += 12
            tensor = Tensor(name, dims, raw_type, offset)
            self.tensors.append(tensor)
            self.tensor_by_name[name] = tensor

        align = alignment
        if align is None:
            align = self.kvs.get("general.alignment", 32)
            if isinstance(align, bytes):
                (align,) = struct.unpack("<I", align)
        self.alignment = align
        self.version = version
        self.n_kv = n_kv
        self.metadata_end = pos
        self.data_base = (pos + align - 1) // align * align
        self.file_size = len(data)
        for t in self.tensors:
            t.size = self.tensor_size(t)

    def tensor_size(self, t):
        native = _CUSTOM_TO_NATIVE.get(t.raw_type, t.raw_type)
        block = gq.GGML_QUANT_SIZES.get(native) or _EXTRA_BLOCK.get(native)
        if block is None:
            return 0
        elems, nbytes = block
        if t.cols % elems != 0:
            return 0
        return (t.cols // elems) * nbytes * t.rows

    def qtype(self, t):
        """gguf.quants enum for a standard (non-packed) tensor type."""
        native = _CUSTOM_TO_NATIVE.get(t.raw_type, t.raw_type)
        try:
            return gq.GGMLQuantizationType(native)
        except ValueError:
            return None

    def read(self, t, fh=None):
        start = self.data_base + t.offset
        return self.data[start : start + t.size]

    def type_name(self, t):
        qt = self.qtype(t)
        native = _CUSTOM_TO_NATIVE.get(t.raw_type, t.raw_type)
        name = qt.name if qt is not None else _EXTRA_NAMES.get(native, f"UNKNOWN_{native}")
        return f"PACKED_{name}" if native != t.raw_type else name

    def close(self):
        try:
            self.data.close()
        except Exception:
            pass
        try:
            self._fh.close()
        except Exception:
            pass


def write_gguf(path, template, entries, alignment=None):
    """Write a GGUF with the template KV section and `entries` = [(name, dims, type, bytes)]."""
    alignment = alignment or template.alignment
    with open(template.path, "rb") as f:
        raw = f.read(template.kv_end)
    kv_section = raw[24:]
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<Q", len(entries)))
        f.write(struct.pack("<Q", template.n_kv))
        f.write(kv_section)
        offset = 0
        for name, dims, raw_type, data in entries:
            name_b = name.encode()
            f.write(struct.pack("<Q", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack("<" + "Q" * len(dims), *dims))
            f.write(struct.pack("<I", raw_type))
            f.write(struct.pack("<Q", offset))
            offset = (offset + len(data) + alignment - 1) // alignment * alignment
        header_len = f.tell()
        f.write(b"\0" * ((alignment - header_len % alignment) % alignment))
        for i, (_, _, _, data) in enumerate(entries):
            f.write(data)
            if i + 1 < len(entries):
                f.write(b"\0" * ((alignment - len(data) % alignment) % alignment))


# ---------------------------------------------------------------------------
# HuggingFace safetensors LoRA adapter
# ---------------------------------------------------------------------------

_ST_DTYPES = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "F64": np.dtype("<f8"),
}


class SafeTensors:
    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(n))
            self.base = 8 + n
        self._data = np.memmap(self.path, dtype=np.uint8, mode="r", offset=self.base)

    def get(self, name):
        meta = self.header[name]
        start, end = meta["data_offsets"]
        raw = np.asarray(self._data[start:end])
        dtype = _ST_DTYPES[meta["dtype"]]
        arr = raw.view(dtype)
        if meta["dtype"] == "BF16":
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        elif meta["dtype"] == "F16":
            arr = arr.astype(np.float32)
        else:
            arr = arr.astype(np.float32)
        return arr.reshape(meta["shape"])

    def keys(self):
        return [k for k in self.header if k != "__metadata__"]


_HF_TO_GGUF = {
    "self_attn.q_proj.linear": "attn_q",
    "self_attn.k_proj.linear": "attn_k",
    "self_attn.v_proj.linear": "attn_v",
    "self_attn.o_proj.linear": "attn_output",
    "self_attn.o_proj.gate_proj": "attn_gate",
}
_GGUF_TO_HF = {v: k for k, v in _HF_TO_GGUF.items()}

_LAYER_RE = re.compile(r"layers\.(\d+)\.(.+)$")


def load_lora(lora_dir):
    """Return (pairs, meta) with pairs[(layer, gguf_suffix)] = (A, B)."""
    lora_dir = Path(lora_dir)
    cfg = json.loads((lora_dir / "adapter_config.json").read_text())
    if cfg.get("peft_type") != "LORA":
        raise SystemExit("adapter_config.json is not a PEFT LoRA config")
    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    if cfg.get("fan_in_fan_out"):
        raise SystemExit("fan_in_fan_out adapters are not supported")
    st = SafeTensors(lora_dir / "adapter_model.safetensors")
    a_map, b_map = {}, {}
    for key in st.keys():
        m = _LAYER_RE.search(key)
        if not m:
            continue
        layer = int(m.group(1))
        rest = m.group(2)
        for suffix, gguf_suffix in _HF_TO_GGUF.items():
            if rest.startswith(suffix + "."):
                which = rest[len(suffix) + 1 :]
                slot = (layer, gguf_suffix)
                if which == "lora_A.weight":
                    a_map[slot] = st.get(key)
                elif which == "lora_B.weight":
                    b_map[slot] = st.get(key)
                break
    pairs = {}
    for slot in sorted(set(a_map) & set(b_map)):
        A, B = a_map[slot], b_map[slot]
        if A.shape[0] != rank or B.shape[1] != rank:
            raise SystemExit(f"{slot}: LoRA rank mismatch: A{A.shape} B{B.shape} r={rank}")
        pairs[slot] = (A, B)
    if len(pairs) != 120:
        raise SystemExit(f"expected 120 attention LoRA pairs, found {len(pairs)}")
    layers = sorted({slot[0] for slot in pairs})
    if layers != list(range(24)):
        raise SystemExit(f"expected layers 0..23, found {layers}")
    meta = {
        "rank": rank,
        "alpha": alpha,
        "peft_scale": alpha / rank,
        "target_modules": sorted(cfg.get("target_modules", [])),
    }
    return pairs, meta


# ---------------------------------------------------------------------------
# Quantized tensor math
# ---------------------------------------------------------------------------

def dequant_tensor(gguf_file, tensor, raw=None):
    qt = gguf_file.qtype(tensor)
    if qt is None:
        raise SystemExit(f"{tensor.name}: type {tensor.raw_type} is not a standard GGML type")
    if raw is None:
        raw = gguf_file.read(tensor)
    elems, nbytes = gq.GGML_QUANT_SIZES[qt]
    if tensor.cols % elems != 0:
        raise SystemExit(f"{tensor.name}: cols {tensor.cols} not divisible by {elems}")
    row_bytes = tensor.cols // elems * nbytes
    if len(raw) != row_bytes * tensor.rows:
        raise SystemExit(f"{tensor.name}: raw size {len(raw)} != {row_bytes * tensor.rows}")
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(tensor.rows, row_bytes)
    out = gq.dequantize(blocks, qt)
    return np.asarray(out, dtype=np.float32).reshape(tensor.rows, tensor.cols)


def quant_tensor(gguf_file, tensor, values):
    qt = gguf_file.qtype(tensor)
    if qt is None:
        raise SystemExit(f"{tensor.name}: type {tensor.raw_type} is not a standard GGML type")
    blocks = gq.quantize(np.ascontiguousarray(values, dtype=np.float32), qt)
    raw = np.asarray(blocks, dtype=np.uint8).tobytes()
    if len(raw) != tensor.size:
        raise SystemExit(f"{tensor.name}: re-quantized size {len(raw)} != original {tensor.size}")
    return raw


def merge_tensor(gguf_file, tensor, A, B, scale):
    """Merge one LoRA pair into one GGUF tensor; return (W+delta f32, stats)."""
    W = dequant_tensor(gguf_file, tensor).astype(np.float64)
    delta = scale * (B.astype(np.float64) @ A.astype(np.float64))
    # Hard transpose check: W is [out, in] (GGUF ne1, ne0) and B@A is [out, in].
    if W.shape != delta.shape:
        raise SystemExit(
            f"{tensor.name}: orientation mismatch W{W.shape} vs B@A{delta.shape} "
            f"(A{A.shape}, B{B.shape})"
        )
    if W.shape[0] == W.shape[1]:
        raise SystemExit(f"{tensor.name}: square matrix cannot prove orientation")
    w_norm = float(np.linalg.norm(W))
    d_norm = float(np.linalg.norm(delta))
    stats = {
        "shape_out_in": [int(W.shape[0]), int(W.shape[1])],
        "quant_type": gguf_file.qtype(tensor).name,
        "rel_delta": d_norm / max(w_norm, 1e-12),
        "cos_delta_W": float((W * delta).sum() / max(w_norm * d_norm, 1e-12)),
        "w_norm": w_norm,
    }
    return np.ascontiguousarray(W + delta, dtype=np.float32), stats


def quant_stats(gguf_file, tensor, values, raw):
    """Error of a re-quantized tensor against W+delta, plus readback vs W."""
    Wq = dequant_tensor(gguf_file, tensor, raw).astype(np.float64)
    W_new = values.astype(np.float64)
    err = Wq - W_new
    W = dequant_tensor(gguf_file, tensor).astype(np.float64)
    w_norm = float(np.linalg.norm(W))
    applied = Wq - W
    requested = W_new - W
    return {
        "quant_rel_err": float(np.linalg.norm(err)) / max(float(np.linalg.norm(W_new)), 1e-12),
        "quant_max_abs_err": float(np.abs(err).max()),
        "readback_rel_delta": float(np.linalg.norm(applied)) / max(w_norm, 1e-12),
        "retained_delta_projection": float(np.vdot(applied, requested)) /
        max(float(np.vdot(requested, requested)), 1e-24),
    }


# ---------------------------------------------------------------------------
# Exact re-quantization with llama.cpp
# ---------------------------------------------------------------------------

DEFAULT_LLAMA_QUANTIZE = r"C:\Users\qwrur\tools\llama\bin\llama-quantize.exe"

# llama-quantize validates a known architecture.  The 120 targets are plain
# 2-D attention matrices, so a minimal `llama` metadata set is enough; none of
# the Inkling-specific tensor rules apply to q/k/v/o/gate.
_ARCH_OVERRIDES = [
    "general.architecture=str:llama",
    "llama.context_length=int:32768",
    "llama.embedding_length=int:2304",
    "llama.block_count=int:24",
    "llama.feed_forward_length=int:6144",
    "llama.attention.head_count=int:18",
    "llama.attention.head_count_kv=int:18",
    "llama.attention.layer_norm_rms_epsilon=float:0.00001",
    "llama.rope.dimension_count=int:128",
]


def write_imatrix_legacy(path, entries):
    """Write llama.cpp's legacy imatrix format: [(name, nval)] with uniform weights."""
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(entries)))
        for name, nval in entries:
            name_b = name.encode()
            f.write(struct.pack("<i", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<i", 1))          # ncall
            f.write(struct.pack("<i", nval))       # nval
            f.write(np.ones(nval, dtype="<f4").tobytes())


# IQ types whose llama.cpp quantizer can consume importance weights.  A
# uniform (all-ones) matrix is neutral, so it is safe for every one of them.
_IMATRIX_TYPES = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ4_XS"}


def find_llama_quantize(explicit=None):
    for cand in (explicit, os.environ.get("LLAMA_QUANTIZE"), DEFAULT_LLAMA_QUANTIZE,
                 shutil.which("llama-quantize")):
        if cand and os.path.isfile(cand):
            return cand
    return None


def quantize_batch_llama(base, merged, quant_bin, keep_temp=False):
    """Re-quantize [(tensor, f32 values)] with the exact llama.cpp quantizer.

    A metadata-compatible mini GGUF holding only these tensors as F32 is fed
    to llama-quantize together with a per-tensor type override file, so every
    target gets its original GGML type back.  IQ3_XXS requires an importance
    matrix; a uniform (all-ones) one is supplied, the neutral choice.
    """
    tmpdir = tempfile.mkdtemp(prefix="antiloop-splice-")
    try:
        f32_path = os.path.join(tmpdir, "mini-f32.gguf")
        q_path = os.path.join(tmpdir, "mini-quant.gguf")
        types_path = os.path.join(tmpdir, "types.txt")
        entries, type_lines, imatrix = [], [], []
        for tensor, values in merged:
            qt = base.qtype(tensor)
            if qt is None:
                raise SystemExit(f"{tensor.name}: type {tensor.raw_type} cannot be re-quantized")
            entries.append((tensor.name, tensor.dims, 0,
                            np.ascontiguousarray(values, dtype="<f4").tobytes()))
            type_lines.append(f"{tensor.name}={qt.name.lower()}")
            if qt.name in _IMATRIX_TYPES:
                imatrix.append((tensor.name, tensor.cols))
        write_gguf(f32_path, base, entries)
        del entries
        Path(types_path).write_text("\n".join(type_lines))

        cmd = [quant_bin]
        for ov in _ARCH_OVERRIDES:
            cmd += ["--override-kv", ov]
        if imatrix:
            imatrix_path = os.path.join(tmpdir, "imatrix.dat")
            write_imatrix_legacy(imatrix_path, imatrix)
            cmd += ["--imatrix", imatrix_path]
        cmd += ["--tensor-type-file", types_path, f32_path, q_path, "Q8_0"]
        type_summary = ", ".join(sorted({base.qtype(t).name for t, _ in merged}))
        print(f"[quant] llama-quantize: {len(merged)} tensors ({type_summary})")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            sys.stderr.write((res.stdout or "")[-4000:])
            sys.stderr.write((res.stderr or "")[-4000:])
            raise SystemExit(f"llama-quantize failed with exit code {res.returncode}")

        # llama-quantize always writes 32-byte aligned data (GGUF_DEFAULT_ALIGNMENT),
        # even though it copies our general.alignment=4096 metadata verbatim.
        out = Gguf(q_path, alignment=32)
        try:
            raw_by_name = {}
            for tensor, _ in merged:
                got = out.tensor_by_name.get(tensor.name)
                if got is None:
                    raise SystemExit(f"{tensor.name}: missing from llama-quantize output")
                if tuple(got.dims) != tuple(tensor.dims):
                    raise SystemExit(f"{tensor.name}: shape changed {got.dims} != {tensor.dims}")
                if got.raw_type != base.qtype(tensor).value:
                    raise SystemExit(f"{tensor.name}: type changed to {out.qtype(got).name} "
                                     f"(expected {base.qtype(tensor).name})")
                if got.size != tensor.size:
                    raise SystemExit(f"{tensor.name}: size {got.size} != original {tensor.size}")
                raw_by_name[tensor.name] = out.read(got)
        finally:
            out.close()
        return raw_by_name
    finally:
        if keep_temp:
            print(f"[quant] kept temp files in {tmpdir}")
        else:
            shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Byte-exact untouched-region verification
# ---------------------------------------------------------------------------

def compare_ranges(path_a, path_b, ranges, chunk=1 << 24):
    """Assert two files are identical outside the given (start, end) ranges."""
    ranges = sorted(ranges)
    with open(path_a, "rb") as fa, open(path_b, "rb") as fb:
        pos = 0
        for start, end in ranges + [(os.path.getsize(path_a), os.path.getsize(path_a))]:
            _compare_span(fa, fb, pos, start, chunk)
            pos = end
        fa.seek(0, 2)
        fb.seek(0, 2)
        if fa.tell() != fb.tell():
            raise SystemExit("file sizes differ")


def write_f16_attention(path, base, merged, verify):
    """Change only the merged tensors to F16 and preserve every other payload."""
    patched = {t.name: np.ascontiguousarray(values, dtype="<f2") for t, values in merged}
    with tempfile.NamedTemporaryFile(dir=Path(path).parent, suffix=".gguf", delete=False) as tmp:
        scratch = tmp.name
    entries = []
    try:
        for t in base.tensors:
            start = base.data_base + t.offset
            data = (memoryview(patched[t.name]).cast("B") if t.name in patched else
                    memoryview(base.data)[start:start + t.size])
            if not t.size or (t.name not in patched and len(data) != t.size):
                raise SystemExit(f"{t.name}: invalid source extent")
            entries.append((t.name, t.dims, 1 if t.name in patched else t.raw_type, data))
        write_gguf(scratch, base, entries)
        staged = Gguf(scratch)
        try:
            for t, (_, _, qtype, data) in zip(staged.tensors, entries, strict=True):
                orig = base.tensor_by_name[t.name]
                if t.dims != orig.dims or t.raw_type != qtype or t.size != len(data):
                    raise SystemExit(f"{t.name}: size, shape or quant type changed during write")
                if verify or t.name in patched:
                    start = staged.data_base + t.offset
                    for off in range(0, t.size, 1 << 24):
                        n = min(1 << 24, t.size - off)
                        if staged.data[start + off:start + off + n] != data[off:off + n].tobytes():
                            raise SystemExit(f"{t.name}: tensor bytes changed during write")
        finally:
            staged.close()
        os.replace(scratch, path)
    finally:
        for _, _, _, data in entries:
            data.release()
        Path(scratch).unlink(missing_ok=True)
    return patched


def _compare_span(fa, fb, start, end, chunk):
    fa.seek(start)
    fb.seek(start)
    remaining = end - start
    offset = start
    while remaining > 0:
        n = min(chunk, remaining)
        a = fa.read(n)
        b = fb.read(n)
        if a != b:
            for i, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    raise SystemExit(f"untouched byte differs at {offset + i}")
            raise SystemExit(f"untouched byte differs at {offset}")
        offset += n
        remaining -= n


def sha256_range(path, start, end, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        remaining = end - start
        while remaining > 0:
            data = f.read(min(chunk, remaining))
            h.update(data)
            remaining -= len(data)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def find_input(explicit):
    if explicit:
        return explicit
    root = os.environ.get("ZEINK_MODELS_DIR")
    dirs = [d for d in (root, "models", "..", os.path.join(os.environ.get("USERPROFILE", ""), "llm")) if d]
    for name in ("Inkling-2-Mini-Ora-2.6bpw.zeink", "Inkling-2-Mini-Ora-2.6bpw.gguf",
                 "Inkling-2-Mini-GSQ-RCO-IQ2_S.zeink", "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf"):
        for d in dirs:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                return p
    raise SystemExit("no base model found; pass --input")


def default_lora_dir():
    p = os.environ.get("ANTILOOP_LORA_DIR")
    if p:
        return p
    for d in ("antiloop-lora", os.path.join(os.environ.get("USERPROFILE", ""), "llm", "antiloop-lora")):
        if os.path.isfile(os.path.join(d, "adapter_model.safetensors")):
            return d
    return None


def inspect_tensors(path):
    base = Gguf(path)
    try:
        counts = Counter()
        families = defaultdict(Counter)
        tensors = {}
        for t in base.tensors:
            name = base.type_name(t)
            start = base.data_base + t.offset
            if not t.size or start + t.size > base.file_size:
                raise SystemExit(f"{t.name}: invalid type, shape or file extent")
            family = re.sub(r"^blk\.\d+\.", "", t.name)
            counts[name] += 1
            families[family][name] += 1
            tensors[t.name] = {"type": name, "type_id": t.raw_type, "shape": t.dims,
                               "bytes": t.size, "file_offset": start}
        return {"input": str(path), "size": base.file_size, "tensor_count": len(tensors),
                "counts": counts, "families": dict(families), "tensors": tensors}
    finally:
        base.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lora-dir", default=default_lora_dir(), help="PEFT adapter directory")
    ap.add_argument("--input", default=None, help="base .zeink/.gguf (auto: Ora-2.6bpw)")
    ap.add_argument("--output", default=None, help="spliced output (default: <base>-AntiLoop-v3<suffix>)")
    ap.add_argument("--merge-scale", type=float, default=1.0)
    ap.add_argument("--layers", default="", help="comma-separated layer filter (debug)")
    ap.add_argument("--dry-run", action="store_true", help="compute metrics without writing")
    ap.add_argument("--in-place", action="store_true", help="patch the input file directly")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-byte-verify", action="store_true")
    ap.add_argument("--quantizer", choices=["auto", "python", "llama"], default="auto",
                    help="re-quantizer backend (auto: llama for non-Q8_0 types)")
    ap.add_argument("--attention-f16", action="store_true",
                    help="keep merged attention in F16 so low-bit requantization cannot erase the LoRA delta")
    ap.add_argument("--llama-quantize", default=None, help="path to llama-quantize")
    ap.add_argument("--keep-temp", action="store_true", help="keep llama-quantize temp files")
    ap.add_argument("--report", default=None)
    ap.add_argument("--inspect", action="store_true", help="report every tensor and quant counts without splicing")
    ap.add_argument("--expect-mean", type=float, default=0.00168)
    ap.add_argument("--mean-tol", type=float, default=0.00040)
    ap.add_argument("--expect-max", type=float, default=0.00277)
    ap.add_argument("--max-tol", type=float, default=0.00120)
    args = ap.parse_args(argv)

    if args.inspect:
        report = json.dumps(inspect_tensors(find_input(args.input)), indent=2, sort_keys=True)
        if args.report:
            Path(args.report).write_text(report + "\n", encoding="utf-8")
        else:
            print(report)
        return 0

    if not args.lora_dir:
        raise SystemExit("no LoRA directory found; pass --lora-dir")
    if args.attention_f16 and (args.in_place or args.quantizer != "auto"):
        ap.error("--attention-f16 requires a separate output and the default --quantizer")
    input_path = find_input(args.input)
    suffix = Path(input_path).suffix.lower()
    output_path = args.output
    if args.in_place:
        output_path = input_path
    elif output_path is None:
        ending = "-AntiLoop-v3-F16-attn" if args.attention_f16 else "-AntiLoop-v3"
        output_path = str(Path(input_path).with_name(Path(input_path).stem + ending + suffix))
    if Path(output_path).suffix.lower() != suffix:
        raise SystemExit("output suffix must match input (pack a .gguf first if you want .zeink)")
    if not args.dry_run and not args.in_place:
        if Path(output_path).resolve() == Path(input_path).resolve():
            ap.error("choose a separate --output or use --in-place")
        if os.path.exists(output_path) and not args.overwrite:
            raise SystemExit(f"{output_path} exists; pass --overwrite")
    layer_filter = {int(x) for x in args.layers.split(",") if x.strip()}

    base = Gguf(input_path)
    pairs, lora_meta = load_lora(args.lora_dir)
    scale = args.merge_scale * lora_meta["peft_scale"]
    targets = []
    for (layer, suffix_name), (A, B) in sorted(pairs.items()):
        if layer_filter and layer not in layer_filter:
            continue
        name = f"blk.{layer}.{suffix_name}.weight"
        tensor = base.tensor_by_name.get(name)
        if tensor is None:
            raise SystemExit(f"{name} missing from {input_path}")
        targets.append((layer, suffix_name, tensor, A, B))
    if not targets:
        raise SystemExit("no target tensors selected")
    print(f"[splice] base={input_path} ({suffix}) tensors={len(base.tensors)}")
    print(f"[splice] lora={args.lora_dir} r={lora_meta['rank']} alpha={lora_meta['alpha']} "
          f"scale={scale:g} targets={len(targets)}")

    types = {base.qtype(t).name for _, _, t, _, _ in targets}
    use_llama = not args.attention_f16 and (args.quantizer == "llama" or (args.quantizer == "auto" and bool(types - {"Q8_0"})))
    quant_bin = find_llama_quantize(args.llama_quantize) if use_llama else None
    if use_llama and not quant_bin:
        raise SystemExit("llama-quantize not found; pass --llama-quantize or set LLAMA_QUANTIZE")
    if not use_llama and not args.attention_f16 and types - {"Q8_0"}:
        raise SystemExit(f"{sorted(types - {'Q8_0'})} need llama-quantize "
                         "(the gguf python package only quantizes Q8_0)")
    backend = "fp16" if args.attention_f16 else ("llama.cpp" if use_llama else "gguf-python")
    print(f"[splice] quantizer={backend}")

    if args.dry_run:
        print("[splice] DRY RUN: no bytes will be written")
    elif not args.in_place and not args.attention_f16:
        print(f"[splice] copying base -> {output_path}")
        shutil.copyfile(input_path, output_path)

    merged = []
    entries = {}
    for layer, suffix_name, tensor, A, B in targets:
        values, stats = merge_tensor(base, tensor, A, B, scale)
        merged.append((tensor, values))
        entries[tensor.name] = {
            "layer": layer,
            "hf_module": _GGUF_TO_HF[suffix_name],
            "gguf_name": tensor.name,
            **stats,
        }

    if args.attention_f16:
        patched = ({t.name: values.astype("<f2") for t, values in merged} if args.dry_run else
                   write_f16_attention(output_path, base, merged, not args.no_byte_verify))
        for tensor, values in merged:
            W = dequant_tensor(base, tensor).astype(np.float64)
            wanted = values.astype(np.float64)
            written = patched[tensor.name].astype(np.float64)
            delta = wanted - W
            entries[tensor.name].update({
                "output_type": "F16",
                "quant_rel_err": float(np.linalg.norm(written - wanted)) / max(float(np.linalg.norm(wanted)), 1e-12),
                "quant_max_abs_err": float(np.abs(written - wanted).max()),
                "readback_rel_delta": float(np.linalg.norm(written - W)) / max(float(np.linalg.norm(W)), 1e-12),
                "retained_delta_projection": float(np.vdot(written - W, delta)) / max(float(np.vdot(delta, delta)), 1e-24),
            })
        raw_by_name = None
    elif use_llama:
        raw_by_name = quantize_batch_llama(base, merged, quant_bin, args.keep_temp)
    else:
        raw_by_name = {t.name: quant_tensor(base, t, v) for t, v in merged}

    target_ranges = []
    fh = open(output_path, "r+b") if not args.dry_run and not args.attention_f16 else None
    try:
        for idx, (tensor, values) in enumerate(merged, 1):
            if raw_by_name is None:
                continue
            raw = raw_by_name[tensor.name]
            entries[tensor.name].update(quant_stats(base, tensor, values, raw))
            start = base.data_base + tensor.offset
            target_ranges.append((start, start + tensor.size))
            if fh is not None:
                fh.seek(start)
                fh.write(raw)
                fh.flush()
                fh.seek(start)
                if fh.read(len(raw)) != raw:
                    raise SystemExit(f"{tensor.name}: readback mismatch")
            if idx % 10 == 0 or idx == len(merged):
                e = entries[tensor.name]
                print(f"[splice] {idx}/{len(merged)} {tensor.name} rel={e['rel_delta']*100:.3f}% "
                      f"quant_err={e['quant_rel_err']*100:.3f}%")
    finally:
        if fh is not None:
            fh.close()

    rels = [e["rel_delta"] for e in entries.values()]
    qerrs = [e["quant_rel_err"] for e in entries.values()]
    mean_rel = sum(rels) / len(rels)
    max_rel = max(rels)
    mean_qerr = sum(qerrs) / len(qerrs)
    print(f"[splice] mean_rel_delta={mean_rel*100:.4f}% max={max_rel*100:.4f}% "
          f"mean_quant_err={mean_qerr*100:.4f}% tensors={len(rels)}")
    print(f"[splice] expected mean={args.expect_mean*100:.3f}% max={args.expect_max*100:.3f}% "
          f"(tolerance +/-{args.mean_tol*100:.2f}% mean)")

    if args.attention_f16 and not args.dry_run and not args.no_byte_verify:
        print("[verify] OK: all non-attention tensor payloads are byte-identical")
    elif not args.dry_run and not args.in_place and not args.no_byte_verify:
        print("[verify] hashing every byte outside the spliced ranges ...")
        compare_ranges(input_path, output_path, target_ranges)
        print("[verify] OK: all non-attention tensors (MoE experts, routers, embeddings, "
              "LM head, ShortConv4, norms, metadata) are BIT-FOR-BIT identical")

    report = {
        "input": input_path,
        "output": None if args.dry_run else output_path,
        "lora_dir": args.lora_dir,
        "lora": lora_meta,
        "merge_scale": args.merge_scale,
        "effective_scale": scale,
        "quantizer": backend,
        "quant_types": sorted(types),
        "spliced_tensors": len(entries),
        "mean_rel_delta": mean_rel,
        "max_rel_delta": max_rel,
        "mean_quant_rel_err": mean_qerr,
        "per_tensor": entries,
    }
    report_path = args.report
    if report_path is None and not args.dry_run:
        report_path = output_path + ".splice.json"
    if report_path:
        Path(report_path).write_text(json.dumps(report, indent=2))
        print(f"[splice] report -> {report_path}")

    ok = abs(mean_rel - args.expect_mean) <= args.mean_tol and max_rel <= args.expect_max + args.max_tol
    if not ok:
        print("[splice] WARNING: relative delta outside the expected AntiLoop v3 range")
        return 1
    print("[splice] PASS: orientation, quant types and relative delta match AntiLoop v3")
    return 0


if __name__ == "__main__":
    sys.exit(main())

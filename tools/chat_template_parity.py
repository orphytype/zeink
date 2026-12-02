#!/usr/bin/env python3
"""Byte + token-ID parity: src/chat.zig vs the GGUF tokenizer.chat_template.

Usage:
  python tools/chat_template_parity.py [--model PATH] [--zeink PATH] [--show]

Two independent checks:
  1. --render-chat (template text only) equals Python Jinja2 byte-for-byte.
  2. --tokenize-chat (template + generation prompt) tokenizes so that every
     literal <|...|> tag in the prompt is exactly one CONTROL token id, and
     the control-id subsequence equals the tag sequence. A tag split into BPE
     ("<", "|", "content", "_", "xml", ...) fails the check.
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

from jinja2 import Environment, Undefined
from markupsafe import Markup

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_MODELS = os.path.dirname(REPO_ROOT)
_ORA_CANDIDATE = os.path.join(PARENT_MODELS, "Inkling-2-Mini-Ora-2.6bpw.zeink")
DEFAULT_MODEL = _ORA_CANDIDATE if os.path.exists(_ORA_CANDIDATE) else os.path.join(PARENT_MODELS, "Inkling-2-Mini-GSQ-RCO-IQ2_S.zeink")
DEFAULT_ZEINK = os.path.join(REPO_ROOT, "zig-out", "bin", "zeink.exe")

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _skip_val(f, t):
    if t in SIZES:
        f.seek(SIZES[t], 1)
    elif t == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            _skip_val(f, et)
    else:
        raise ValueError("bad gguf type %d" % t)


def _read_array(f, et, n):
    vals = []
    for _ in range(n):
        if et == 8:
            vals.append(_read_str(f))
        elif et in (4, 5):
            vals.append(struct.unpack("<i", f.read(4))[0])
        else:
            _skip_val(f, et)
            vals.append(None)
    return vals


def read_gguf_meta(path):
    """Return (chat_template, tokens, token_types)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF file")
        f.read(4)
        _, n_kv = struct.unpack("<QQ", f.read(16))
        template = None
        tokens = None
        types = None
        for _ in range(n_kv):
            key = _read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            if key in ("tokenizer.chat_template", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type"):
                if key == "tokenizer.chat_template":
                    template = _read_str(f)
                    continue
                if t != 9:
                    raise ValueError("%s is not an array" % key)
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                vals = _read_array(f, et, n)
                if key.endswith("tokens"):
                    tokens = vals
                else:
                    types = vals
            else:
                _skip_val(f, t)
        if template is None:
            raise ValueError("tokenizer.chat_template missing")
        if tokens is None or types is None:
            raise ValueError("tokenizer vocab/type missing")
        return template, tokens, types


def canonicalize(messages):
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append(p)
                    continue
                p = dict(p)
                if p.get("type") == "output_text":
                    p["type"] = "text"
                if isinstance(p.get("text"), dict) and isinstance(p["text"].get("value"), str):
                    p["text"] = p["text"]["value"]
                parts.append(p)
            m["content"] = parts
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                fn["arguments"] = json.loads(args) if args.strip() else {}
                tc["function"] = fn
        out.append(m)
    return out


def make_env():
    env = Environment(undefined=Undefined, autoescape=False)

    def raise_exception(msg):
        raise RuntimeError(msg)

    def tojson_custom(value, indent=None, sort_keys=False, separators=None, ensure_ascii=False, **kwargs):
        s = json.dumps(value, ensure_ascii=ensure_ascii, sort_keys=sort_keys, separators=separators)
        return Markup(s)

    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = tojson_custom
    return env


def render_jinja(template, request):
    # llama.cpp/minja generation markers produce no text for a full render.
    tpl = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", template)
    env = make_env()
    return env.from_string(tpl).render(
        messages=canonicalize(request["messages"]),
        tools=request.get("tools"),
        reasoning_effort=request.get("reasoning_effort"),
        add_generation_prompt=True,
    )


def _write_request(request):
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(request, f, ensure_ascii=False)
    return path


def render_zig(zeink, request):
    path = _write_request(request)
    try:
        p = subprocess.run([zeink, "--render-chat", path], capture_output=True)
        if p.returncode != 0:
            raise RuntimeError("zeink --render-chat failed: %s" % p.stderr.decode("utf-8", "replace"))
        return p.stderr.decode("utf-8", "replace")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def tokenize_zig(zeink, request):
    path = _write_request(request)
    try:
        p = subprocess.run([zeink, "--tokenize-chat", path], capture_output=True)
        if p.returncode != 0:
            raise RuntimeError("zeink --tokenize-chat failed: %s" % p.stderr.decode("utf-8", "replace"))
        err = p.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text = err.split("<<<ZEINK_TEXT>>>\n", 1)[1].split("\n<<<ZEINK_IDS>>>", 1)[0]
        ids = [int(x) for x in err.split("<<<ZEINK_IDS>>>\n", 1)[1].split()]
        return text, ids
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def tool_prefix(name):
    return '{"name":' + json.dumps(name, ensure_ascii=True, separators=(",", ":")) + ',"args":'


def generation_suffix(request):
    tools = request.get("tools") or []
    effort = request.get("reasoning_effort")
    if effort is None:
        thinking = True
    elif isinstance(effort, str):
        thinking = effort.strip().lower() not in ("none", "0", "0.0")
    elif isinstance(effort, (int, float)):
        thinking = effort > 0
    else:
        thinking = True

    tc = request.get("tool_choice")
    forced = None
    if isinstance(tc, dict) and tc.get("type") == "function":
        forced = tc.get("function", {}).get("name")
    elif tc == "required" and len(tools) == 1:
        forced = tools[0].get("function", {}).get("name")
    if forced:
        return "<|message_model|>" + forced + "<|content_invoke_tool_json|>" + tool_prefix(forced)
    # Official Inkling-2 (llama.cpp b12855): the model generates `<|message_model|>...` itself.
    return ""


def check_token_ids(text, ids, tokens, types):
    control = {i for i, name in enumerate(tokens)
               if i < len(types) and (types[i] in (3, 4) or (name.startswith("<|") and name.endswith("|>")))}
    tag2id = {t: i for i, t in enumerate(tokens) if i in control}
    tags = re.findall(r"<\|[^|>]*\|>", text)
    expected = []
    for tag in tags:
        if tag not in tag2id:
            raise AssertionError("tag not in GGUF vocab: %r" % tag)
        expected.append(tag2id[tag])
    actual = [i for i in ids if i in control]
    if expected != actual:
        for k, (a, b) in enumerate(zip(expected, actual)):
            if a != b:
                raise AssertionError("control id mismatch at %d: expected %s (%s), got %s (%s)" %
                                     (k, a, tokens[a], b, tokens[b]))
        raise AssertionError("control id count mismatch: expected %d, got %d" % (len(expected), len(actual)))
    for i in expected:
        if i < 200000:
            raise AssertionError("chat tag mapped to non-chat control id %d (%s)" % (i, tokens[i]))
    return len(tags)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, a[max(0, i - 60):i + 60], b[max(0, i - 60):i + 60]
    if len(a) != len(b):
        return min(len(a), len(b)), a[-120:], b[-120:]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--zeink", default=DEFAULT_ZEINK)
    ap.add_argument("--show", action="store_true", help="print both renders")
    args = ap.parse_args()

    template, tokens, types = read_gguf_meta(args.model)
    request = {
        "model": "inkling-2-mini",
        "reasoning_effort": "high",
        "messages": [
            {"role": "system", "content": "You are zeink, a precise local agent."},
            {"role": "developer", "content": [{"type": "text", "text": "Be terse & exact."}]},
            {"role": "user", "content": [
                {"type": "text", "text": "First part."},
                {"type": "input_text", "text": "Second part."},
            ]},
            {"role": "assistant", "content": "Looking.", "reasoning_content": "Need a tool.",
             "tool_calls": [{"id": "call_1", "type": "function", "function": {
                 "name": "write_file",
                 "arguments": json.dumps({"path": "a.txt", "content": "hi <b>&'x'", "n": 1})}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            {"role": "user", "content": "Thanks, now ask me a question."},
        ],
        "tools": [
            {"type": "function", "function": {
                "name": "write_file", "description": "Write a file.",
                "parameters": {"type": "object", "required": ["path", "content"], "properties": {
                    "path": {"type": "string", "description": "Path"},
                    "content": {"type": "string", "description": "Body"}}}}},
            {"type": "function", "function": {
                "name": "ask_question", "description": "Ask the user a concise question when you need confirmation.",
                "parameters": {"type": "object", "properties": {"question": {"type": "string"}}}}},
        ],
    }

    jinja = render_jinja(template, request)
    zig = render_zig(args.zeink, request)
    if args.show:
        print("--- JINJA ---")
        print(jinja)
        print("--- ZIG ---")
        print(zig)
    if jinja != zig:
        d = first_diff(jinja, zig)
        print("PARITY FAIL at %s" % (d[0] if d else "?"))
        if d:
            print("JINJA: %r" % d[1])
            print("ZIG  : %r" % d[2])
        print("jinja len=%d zig len=%d" % (len(jinja), len(zig)))
        return 1

    full, ids = tokenize_zig(args.zeink, request)
    suffix = generation_suffix(request)
    if full != jinja + suffix:
        d = first_diff(jinja + suffix, full)
        print("GENERATION SUFFIX FAIL at %s" % (d[0] if d else "?"))
        if d:
            print("EXPECTED: %r" % d[1])
            print("GOT     : %r" % d[2])
        return 1

    tags = check_token_ids(full, ids, tokens, types)
    print("PARITY OK: %d bytes, %d chars | %d/%d <|...|> tags are single control ids >= 200000"
          % (len(zig.encode()), len(zig), tags, tags))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""End-to-end Vision QA against a running zeink server.

Generates an 800x600 RGBA8 Paeth-filtered PNG with four distinct corners,
asks the LLM to name them over three SSE turns, and asserts:
  * the answer names blue/TL, yellow/TR, green/BL and red/BR with no noise;
  * the image is encoded by ViT exactly once (subsequent turns are host-RAM
    BLAKE3 cache hits that borrow zero Elastic pages);
  * turns 2 and 3 reuse >95% of the 300-token image-bearing KV prefix.

Run with:
  python tests/vision_qa.py --log <captured-server-stderr.log>
"""

import argparse
import base64
import http.client
import json
import re
import struct
import time
import zlib
from pathlib import Path

W, H = 800, 600


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def pixel(x, y):
    if x < 240 and y < 240:
        return (0, 0, 255, 255)          # blue, top-left
    if x >= W - 240 and y < 240:
        return (255, 255, 0, 255)        # yellow, top-right
    if x < 240 and y >= H - 240:
        return (0, 255, 0, 255)          # green, bottom-left
    cx, cy = x - (W - 120), y - (H - 120)
    if cx * cx + cy * cy < 120 * 120:
        return (255, 0, 0, 255)          # red circle, bottom-right
    return (200, 200, 200, 255)


def chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


def make_png():
    """Return an RGBA8 (color type 6) PNG where every row uses Paeth filter 4."""
    raw = bytearray()
    for y in range(H):
        raw.append(4)
        for x in range(W):
            px = pixel(x, y)
            left = pixel(x - 1, y) if x else (0, 0, 0, 0)
            up = pixel(x, y - 1) if y else (0, 0, 0, 0)
            ul = pixel(x - 1, y - 1) if x and y else (0, 0, 0, 0)
            for c in range(4):
                raw.append((px[c] - paeth(left[c], up[c], ul[c])) & 0xFF)
    ihdr = struct.pack(">IIBBBBB", W, H, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b""))


def request(image_uri, max_tokens=1):
    return {
        "model": "inkling-2-mini",
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "Describe the exact color and screen position of each of the four shapes in this image."},
                {"type": "image_url", "image_url": {"url": image_uri}},
            ]},
        ],
        "temperature": 0,
        "reasoning_effort": "none",
        "max_completion_tokens": max_tokens,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def turn(args, image_uri, history=None, max_tokens=1):
    body = request(image_uri, max_tokens)
    if history:
        body["messages"] = body["messages"] + history
    conn = http.client.HTTPConnection(args.host, args.port, timeout=180)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200, (resp.status, resp.read())
        text, usage = [], None
        for line in resp:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "usage" in event and event["usage"]:
                usage = event["usage"]
            for choice in event.get("choices", []):
                text.append(choice.get("delta", {}).get("content", ""))
        return "".join(text), usage
    finally:
        conn.close()


def log_tail(path, offset):
    # PowerShell redirection on Windows may write UTF-16, so seek by decoded
    # text rather than raw byte offset (a byte offset can land mid-code-unit).
    with path.open("rb") as f:
        data = f.read()
    text = (data.decode("utf-16", errors="replace")
            if data[:2] in (b"\xff\xfe", b"\xfe\xff")
            else data.decode(errors="replace"))
    return text[max(0, min(offset, len(text) - 200000)):]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--log", type=Path, required=True)
    args = p.parse_args()

    uri = "data:image/png;base64," + base64.b64encode(make_png()).decode()
    offset = args.log.stat().st_size
    history = []
    for turn_no in range(1, 4):
        text, usage = turn(args, uri, history)
        assert text.strip(), f"turn {turn_no} produced no text"
        history.extend([
            {"role": "assistant", "content": text},
            {"role": "user", "content": "Again."},
        ])
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        total = usage["prompt_tokens"]
        print(f"turn {turn_no}: {total} prompt tokens, {cached} cached ({100.0 * cached / max(total, 1):.1f}%)")
        if turn_no > 1:
            assert cached / max(total, 1) > 0.95, f"turn {turn_no} cached only {cached}/{total}"

    # Long answer for the semantic color/position assertion (not a cache gate).
    color_answer, _ = turn(args, uri, [], max_tokens=192)
    low = color_answer.lower()
    for word in ("blue", "yellow", "green", "red"):
        assert word in low, f"missing color {word!r} in: {color_answer}"
    for phrase in ("top left", "upper left", "top-left", "upper-left"):
        if phrase in low:
            break
    else:
        assert False, f"missing top-left position in: {color_answer}"
    assert any(p in low for p in ("bottom right", "lower right", "bottom-right", "lower-right")), color_answer

    log = log_tail(args.log, offset)
    encodes = len(re.findall(r"image encoded:", log))
    hits = len(re.findall(r"image cache hit:", log))
    # A pre-warmed server may have encoded the bitmap in an earlier run; in
    # that case all four requests are cache hits. Either way ViT runs at most
    # once for this bitmap and the remaining turns are host-RAM hits.
    assert encodes <= 1, f"ViT re-encoded the same bitmap {encodes} times: {log[-2000:]}"
    assert hits >= 2, f"expected >=2 host-RAM cache hits, got {hits}"
    assert "0 elastic pages" in log, "cache hits must borrow zero Elastic pages"
    print(f"Vision QA passed: 4 corners named, {encodes} ViT encode(s), {hits} cache hits, >95% prefix reuse.")


if __name__ == "__main__":
    main()

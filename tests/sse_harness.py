"""Run against a dedicated zeink server with DFlash 2 enabled and captured stderr.

For the SVG regression, use Start-Zeink.ps1 -FastModel -DraftDepth 7 to
pin the draft depth alongside the request seed.
"""

import argparse
import http.client
import json
import re
import socket
import struct
import sys
import time
from pathlib import Path
from xml.etree import ElementTree


def connect(args):
    return http.client.HTTPConnection(args.host, args.port, timeout=20)


def post(args, path, body):
    conn = connect(args)
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    response = conn.getresponse()
    assert response.status == 200, (response.status, response.read())
    return conn, response


def events(response, deadline=None):
    while line := response.readline():
        if deadline is not None:
            assert time.monotonic() < deadline, "SSE stream exceeded its completion deadline"
        if line.startswith(b":"):
            yield line.rstrip().decode()
        elif line.startswith(b"data: "):
            data = line[6:].strip()
            if data == b"[DONE]":
                return
            yield json.loads(data)
    raise AssertionError("SSE ended without [DONE]")


def request(messages, temperature, **extra):
    return {
        "model": "inkling-2-mini",
        "messages": messages,
        "temperature": temperature,
        "reasoning_effort": "none",
        "max_completion_tokens": 48,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "store": False,
        "metadata": {"test": "sse"},
        **extra,
    }


def collect(args, body, check_prefill=False, timeout=None):
    started = time.monotonic()
    conn, response = post(args, "/v1/chat/completions", body)
    try:
        if check_prefill:
            assert time.monotonic() - started < 5, "streaming headers exceeded five seconds"
        assert response.getheader("Content-Type") == "text/event-stream"
        assert response.getheader("Cache-Control") == "no-cache"
        assert response.getheader("X-Accel-Buffering") == "no"
        parts = []
        last_ping = time.monotonic()
        waiting_for_token = check_prefill
        for part in events(response, started + timeout if timeout is not None else None):
            if waiting_for_token:
                now = time.monotonic()
                assert now - last_ping < 5, "prefill stopped sending SSE bytes for five seconds"
                if part == ": ping":
                    last_ping = now
                elif isinstance(part, dict) and generated_text([part]):
                    waiting_for_token = False
            parts.append(part)
        assert parts[0]["choices"][0]["delta"]["role"] == "assistant"
        assert all("error" not in part for part in parts if isinstance(part, dict))
        assert parts[-1]["usage"] is not None
        return parts, parts[-1]["usage"]
    finally:
        conn.close()


def generated_text(parts):
    return "".join(
        choice["delta"].get("content", "")
        for part in parts if isinstance(part, dict)
        for choice in part["choices"]
    )


def read_log(path, offset):
    # Detect the encoding from the start of the file (a mid-file slice has no
    # BOM), then return the decoded tail. PowerShell redirection writes UTF-16.
    with path.open("rb") as log:
        data = log.read()
    text = (data.decode("utf-16", errors="replace")
            if data[:2] in (b"\xff\xfe", b"\xfe\xff")
            else data.decode(errors="replace"))
    return text[max(0, min(offset, len(text) - 200000)):]


def wait_log(path, offset, pattern):
    deadline = time.monotonic() + 20
    text = ""
    while time.monotonic() < deadline:
        text = read_log(path, offset)
        if re.search(pattern, text):
            return text
        time.sleep(0.2)
    raise AssertionError(f"{pattern!r} missing from server log: {text}")


def reset_socket(conn, response):
    fmt = "HH" if sys.platform == "win32" else "ii"
    # http.client hands the socket to the response for Connection: close.
    sock = conn.sock or response.fp.raw._sock
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack(fmt, 1, 0))
    response.close()
    conn.close()


def thinking_cutoff(args):
    position = args.log.stat().st_size
    parts, _ = collect(args, request(
        [{"role": "user", "content": "make pelican on the bike svg"}],
        0.6,
        reasoning_effort="medium",
        thinking={"budget_tokens": 128},
        max_completion_tokens=4096,
    ), timeout=120)

    deltas = [choice["delta"] for part in parts if isinstance(part, dict) for choice in part["choices"]]
    closing = [i for i, delta in enumerate(deltas) if delta.get("reasoning_content") == ""]
    assert len(closing) == 1, "expected exactly one forced reasoning close"
    close = closing[0]
    assert any(delta.get("reasoning_content") for delta in deltas[:close])
    assert not any("content" in delta for delta in deltas[:close]), "answer started before the reasoning cutoff"
    assert not any("reasoning_content" in delta for delta in deltas[close + 1:]), "reasoning reopened after cutoff"
    svg = re.search(r"<svg\b.*?</svg>", generated_text(parts), re.DOTALL)
    assert svg is not None, "expected a complete SVG in the streamed answer"
    root = ElementTree.fromstring(svg.group())
    assert root.tag in ("svg", "{http://www.w3.org/2000/svg}svg") and len(root) > 0
    assert parts[-2]["choices"][0]["finish_reason"] == "stop", parts[-2]

    log = wait_log(args.log, position, r"DFlash2=[1-9]\d*[^\n]*thinking=128 tok accepted=[1-9]\d*/\d+")
    assert re.search(r"\r\[zeink\] active: pos=\d+ decoded=\d+ tok \([\d.]+ tok/s\) phase=answer", log)
    print("128-token DFlash 2 thinking cutoff, SVG, terminal heartbeat, and SSE [DONE] passed.")


def main(args):
    log_start = args.log.stat().st_size
    filler = "".join(f"Record {i}: north wind; blue water; evening light.\n" for i in range(2300))
    messages = [
        {"role": "developer", "content": [{"type": "text", "text": "Answer the user in plain text."}]},
        {"role": "user", "content": filler + "\nWrite a paragraph describing a harbor."},
    ]
    for temperature in (0.7, 1.0, 0.7):
        position = args.log.stat().st_size
        parts, usage = collect(args, request(messages, temperature), check_prefill=len(messages) == 2)
        assert usage["prompt_tokens"] >= 32768, usage
        if len(messages) == 2:
            assert ": ping" in parts, "expected a heartbeat during cold long prefill"
        else:
            assert usage["prompt_tokens_details"]["cached_tokens"] >= 32768, usage
        wait_log(args.log, position, r"DFlash2=[1-9]\d*")
        messages.extend([
            {"role": "assistant", "content": generated_text(parts)},
            {"role": "user", "content": "Continue for several sentences without repeating yourself."},
        ])

    tool = {
        "type": "function",
        "function": {
            "name": "record_note",
            "parameters": {
                "type": "object",
                "properties": {"note": {"type": "string"}},
                "required": ["note"],
            },
        },
    }
    tool_request = request(
        [{"role": "user", "content": [
            {"type": "tool_result", "content": [{"type": "text", "text": "Previous result: ready"}]},
            {"type": "text", "text": "Call record_note with the note 'The blue boat is ready to sail.'"},
        ]}],
        0,
        tools=[tool],
        tool_choice={"type": "function", "function": {"name": "record_note"}},
        parallel_tool_calls=False,
    )
    parts, _ = collect(args, tool_request)
    deltas = [
        call
        for part in parts if isinstance(part, dict)
        for choice in part["choices"]
        for call in choice["delta"].get("tool_calls", [])
    ]
    assert deltas[0]["id"] and deltas[0]["function"]["name"] == "record_note", deltas
    assert sum(bool(call["function"]["arguments"]) for call in deltas) > 1, deltas
    assert all(call["index"] == 0 for call in deltas), deltas
    assert "note" in json.loads("".join(call["function"]["arguments"] for call in deltas)), deltas
    assert parts[-2]["choices"][0]["finish_reason"] == "tool_calls", parts[-2]

    position = args.log.stat().st_size
    body = request(messages, 0.7, max_completion_tokens=1024)
    conn, response = post(args, "/v1/chat/completions", body)
    for event in events(response):
        if isinstance(event, dict) and generated_text([event]):
            reset_socket(conn, response)
            break
    wait_log(args.log, position, r"client disconnected \(aborted at tok [1-9]\d*\)")
    _, usage = collect(args, request(messages, 1.0))
    assert usage["prompt_tokens_details"]["cached_tokens"] >= 32768, usage

    position = args.log.stat().st_size
    fresh = [
        {"role": "developer", "content": "A different prefix for the prefill disconnect case."},
        {"role": "user", "content": filler + "\nWrite a paragraph about a lighthouse."},
    ]
    conn, response = post(args, "/v1/chat/completions", request(fresh, 0.7))
    for event in events(response):
        if event == ": ping":
            reset_socket(conn, response)
            break
    wait_log(args.log, position, r"client disconnected \(aborted at tok 0\)")
    _, usage = collect(args, request(fresh, 0.7))
    assert usage["prompt_tokens_details"]["cached_tokens"] > 0, usage
    with args.log.open("rb") as log:
        log.seek(log_start)
        assert b"conn error: error.WriteFailed" not in log.read()
    print("32K multi-turn SSE, tool deltas, and decode/prefill disconnects passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--thinking-cutoff-only", action="store_true", help="run the seeded SVG cutoff regression against FastModel with DFlash 2")
    args = parser.parse_args()
    if args.thinking_cutoff_only:
        thinking_cutoff(args)
    else:
        main(args)

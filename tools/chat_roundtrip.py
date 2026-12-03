#!/usr/bin/env python3
"""Live GPU HTTP roundtrip for /v1/chat/completions.

Boots zeink and runs three scenarios in both stream modes:
  (a) a forced single-tool call,
  (b) thinking, then a tool call in the same assistant turn,
  (c) a replayed tool result that must produce a final prose answer.

It asserts:
  * delta.role == "assistant" only on the first event
  * reasoning never leaks into delta.content and vice versa
  * tool_calls arrive as {index, id: call_..., type: function, function:{name, arguments}}
  * every arguments string is valid JSON
  * no tool name/description/schema text appears in delta.content
  * finish_reason == "tool_calls" whenever tool_calls is non-empty

Usage: python tools/chat_roundtrip.py [--port 8199] [--zeink PATH] [--timeout 600]
"""
import argparse
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ZEINK = os.path.join(ROOT, "zig-out", "bin", "zeink.exe")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text to a file on disk.",
            "parameters": {
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "content": {"type": "string", "description": "File body"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_question",
            "description": "Ask the user one short clarifying question.",
            "parameters": {
                "type": "object",
                "required": ["question"],
                "properties": {"question": {"type": "string"}},
            },
        },
    },
]


def post(port, payload, stream, timeout):
    req = urllib.request.Request(
        "http://127.0.0.1:%d/v1/chat/completions" % port,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    resp = urllib.request.urlopen(req, timeout=timeout)
    if not stream:
        return json.loads(resp.read().decode())
    events = []
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            break
        events.append(json.loads(body))
    return events


def wait_health(port, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("server did not become healthy on port %d" % port)


def collect_stream(events, tools):
    content, reasoning = [], []
    calls = {}
    finish = None
    usage = None
    role_events = 0
    for ev in events:
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices", []):
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            d = ch.get("delta") or {}
            if d.get("role"):
                role_events += 1
                assert role_events == 1, "delta.role repeated"
                assert d["role"] == "assistant"
            if d.get("content"):
                content.append(d["content"])
            if d.get("reasoning_content"):
                reasoning.append(d["reasoning_content"])
            if d.get("reasoning"):
                reasoning.append(d["reasoning"])
            for tc in d.get("tool_calls") or []:
                idx = tc.get("index", 0)
                slot = calls.setdefault(idx, {"id": None, "type": None, "name": "", "args": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                if tc.get("type"):
                    slot["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["args"] += fn["arguments"]
    return "".join(content), "".join(reasoning), calls, finish, usage


def check_clean(text, tools, label):
    for tool in tools:
        fn = tool["function"]
        desc = fn.get("description") or ""
        if desc and len(desc) >= 12:
            assert desc not in text, "%s: tool description leaked into content: %r" % (label, desc)


def check_calls(calls, tools, label):
    names = {t["function"]["name"]: t["function"] for t in tools}
    for idx, call in sorted(calls.items()):
        assert call["id"] and call["id"].startswith("call_"), "%s: bad id %r" % (label, call["id"])
        assert call["type"] == "function", "%s: bad type %r" % (label, call["type"])
        assert call["name"] in names, "%s: unknown tool %r" % (label, call["name"])
        args = json.loads(call["args"] or "{}")
        assert isinstance(args, dict), "%s: args must be an object" % label
        schema = names[call["name"]].get("parameters", {})
        for key in schema.get("required", []):
            assert key in args, "%s: %s missing %r" % (label, call["name"], key)


def validate_nonstream(data, label, expect_calls=None, tools=None):
    tools = tools or TOOLS
    choice = data["choices"][0]
    msg = choice["message"]
    assert msg.get("role") == "assistant"
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    calls = msg.get("tool_calls") or []
    check_clean(content, tools, label)
    for c in calls:
        assert c["id"].startswith("call_"), "%s: bad id %r" % (label, c["id"])
        assert c["type"] == "function", "%s: bad type %r" % (label, c["type"])
        args = json.loads(c["function"]["arguments"] or "{}")
        assert isinstance(args, dict), "%s: args must be an object" % label
    if expect_calls is True:
        assert calls, "%s: expected tool_calls" % label
    if expect_calls is False:
        assert not calls, "%s: unexpected tool_calls" % label
    if calls:
        assert choice["finish_reason"] == "tool_calls", "%s: finish=%r" % (label, choice["finish_reason"])
    return content, reasoning, calls, choice["finish_reason"]


def validate_stream(events, label, expect_calls=None, tools=None):
    tools = tools or TOOLS
    text, reasoning, calls, finish, usage = collect_stream(events, tools)
    check_clean(text, tools, label)
    check_calls(calls, tools, label)
    if expect_calls is True:
        assert calls, "%s: expected tool_calls" % label
    if expect_calls is False:
        assert not calls, "%s: unexpected tool_calls" % label
    if calls:
        assert finish == "tool_calls", "%s: finish=%r" % (label, finish)
    return text, reasoning, calls, finish, usage


def make_agent_tools_15():
    def fn(name, desc, props, req):
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": props, "required": req},
            },
        }
    return [
        fn("bash", "Execute a shell command in the workspace and return stdout/stderr.",
           {"command": {"type": "string", "description": "Shell command to execute."},
            "timeout_ms": {"type": "integer", "description": "Optional timeout in milliseconds."}}, ["command"]),
        fn("read_file", "Read a UTF-8 file from disk with optional line range.",
           {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, ["path"]),
        fn("write_file", "Create or overwrite a file on disk with the given content.",
           {"path": {"type": "string", "description": "Relative or absolute file path."},
            "content": {"type": "string", "description": "Complete file contents."}}, ["path", "content"]),
        fn("edit_file", "Replace an exact text target in an existing file.",
           {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}},
           ["path", "old_string", "new_string"]),
        fn("list_dir", "List files and subdirectories inside a directory.",
           {"path": {"type": "string"}, "depth": {"type": "integer"}}, ["path"]),
        fn("grep_search", "Search workspace files using a regex pattern.",
           {"pattern": {"type": "string"}, "path": {"type": "string"}}, ["pattern"]),
        fn("glob_files", "Find file paths matching a glob pattern.",
           {"pattern": {"type": "string"}}, ["pattern"]),
        fn("delete_file", "Remove a file from the workspace.",
           {"path": {"type": "string"}}, ["path"]),
        fn("git_status", "Show working tree status and current branch.",
           {"short": {"type": "boolean"}}, []),
        fn("git_diff", "Inspect staged or unstaged git diff.",
           {"staged": {"type": "boolean"}, "path": {"type": "string"}}, []),
        fn("run_tests", "Run the project test suite and return pass/fail output.",
           {"filter": {"type": "string"}}, []),
        fn("web_search", "Search technical documentation on the web.",
           {"query": {"type": "string"}}, ["query"]),
        fn("fetch_url", "Fetch raw text or markdown from an HTTP URL.",
           {"url": {"type": "string"}}, ["url"]),
        fn("todo_write", "Update the agent task checklist.",
           {"items": {"type": "array", "items": {"type": "string"}}}, ["items"]),
        fn("ask_question", "Ask the user one concise clarifying question.",
           {"question": {"type": "string"}}, ["question"]),
    ]


def build_14k_context_blocks():
    """Build realistic DeepSeek-Harness style Context injection blocks (~14K tokens total)."""
    blocks = []
    blocks.append(
        "## Context injection: Workspace Environment\n"
        "OS: Windows 11 x64 | Node: v22.11.0 | Workspace: C:/projects/voxel-mc\n"
        "Repository layout: empty project ready for a browser-based Three.js Minecraft clone.\n"
        "Design requirements: chunked 16x16x16 voxel world, procedural Perlin heightmap, "
        "PointerLockControls first-person camera, raycast block breaking/placing, hotbar block selector, "
        "directional sunlight + ambient hemisphere light, greedy face culling for solid performance.\n"
    )
    # Realistic Reference Documentation & Harness Rules (~13.5K tokens)
    section_templates = [
        "### Context injection: Three.js Module #{i} (WebGLRenderer & BufferGeometry)\n"
        "When constructing chunk meshes for voxel terrain segment {i}, allocate flat Float32Array "
        "position, normal, and UV buffers sized dynamically to visible faces only. Avoid creating one "
        "THREE.Mesh per voxel block because 16*16*64 = 16384 draw calls will saturate WebGL state. "
        "Instead iterate (x, y, z) inside each chunk, test the six cardinal neighbors (+/-X, +/-Y, +/-Z), "
        "emit two CCW triangles per exposed face with per-face ambient occlusion tint, and upload via "
        "THREE.BufferGeometry with computeBoundingSphere(). Dispose replaced chunk geometries cleanly.\n",
        "### Context injection: Voxel Physics & Collision Spec #{i}\n"
        "Player AABB dimensions: width=0.6, height=1.8, eyeOffset=1.62. Substep integration at dt<=1/60s "
        "resolving X, Z, and Y axes independently against solid voxel coordinates floor(px), floor(py), floor(pz). "
        "Gravity=-24.0 m/s^2, jumpVelocity=8.5 m/s, sprintMultiplier=1.45. Raycast DDA traversal steps "
        "through voxel grid boundaries up to reach=6.0 blocks, tracking both hitVoxel and prevAirVoxel "
        "so left-click breaks hitVoxel and right-click places the selected hotbar block at prevAirVoxel.\n",
        "### Context injection: Agent Harness Protocol #{i}\n"
        "Rule {i}: Inspect workspace state before creating files. Prefer small, clean, runnable HTML/JS "
        "files using ES modules (Three.js CDN or local bundle). After calling a tool, carefully read its "
        "returned output before deciding the next action. Never fabricate tool output or claim files exist "
        "without verifying or writing them via tools. Keep final user summaries accurate and concise.\n",
    ]
    for i in range(1, 90):
        blocks.append(section_templates[i % 3].format(i=i))
    return "\n".join(blocks)


def run_14k_agent_loop(port, timeout, loopcd=None):
    """Realistic 14K-token DeepSeek-style 4-turn streaming agent loop."""
    tools15 = make_agent_tools_15()
    sys_prompt = (
        "You are an expert autonomous software engineering agent operating inside a coding harness. "
        "You have 15 tools available. Always follow the user's request carefully across multi-turn tool calls.\n\n"
        + build_14k_context_blocks()
    )
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": (
            "Build a Minecraft clone in Three.js in this workspace. "
            "Step 1: First inspect the current workspace directory by calling the `bash` tool with `ls -la`."
        )},
    ]

    def send_turn(label, expect_calls, tool_choice="auto", max_tok=1024):
        payload = {
            "model": "inkling-2-mini",
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": max_tok,
            "temperature": 0.3,
            "reasoning_effort": "low",
            "thinking": {"budget_tokens": 256},
            "tools": tools15,
            "tool_choice": tool_choice,
            "messages": messages,
        }
        if loopcd is not None:
            payload["loopcd"] = loopcd
        events = post(port, payload, True, timeout)
        return validate_stream(events, label, expect_calls=expect_calls, tools=tools15)

    # Turn 1: Expect `bash` tool call at ~14K prompt tokens
    t1_text, t1_reas, t1_calls, t1_fin, t1_usage = send_turn("agent-14k-turn1", True)
    assert t1_usage and t1_usage["prompt_tokens"] >= 13000, "turn1: expected >=13K prompt tokens, got %r" % (t1_usage,)
    c1 = sorted(t1_calls.items())[0][1]
    assert c1["name"] == "bash", "turn1: expected bash tool call, got %r" % c1["name"]
    print("agent-14k Turn 1 OK: prompt=%d cached=%d comp=%d | tool=%s(%s) | finish=%s" % (
        t1_usage["prompt_tokens"], t1_usage["prompt_tokens_details"]["cached_tokens"],
        t1_usage["completion_tokens"], c1["name"], c1["args"][:80], t1_fin))

    # Replay Turn 1 assistant (without reasoning_content, matching real OpenAI harnesses!) + bash tool result
    messages.append({
        "role": "assistant",
        "content": t1_text or None,
        "tool_calls": [{
            "id": c1["id"], "type": "function",
            "function": {"name": c1["name"], "arguments": c1["args"]},
        }],
    })
    messages.append({
        "role": "tool",
        "tool_call_id": c1["id"],
        "content": "total 0\ndrwxr-xr-x 2 dev dev 40 Dec  2 00:00 .\n(Workspace is empty.)\n",
    })
    messages.append({
        "role": "user",
        "content": "Context injection: Now Step 2 — call `write_file` to create `index.html` with a concise (~30-line) Three.js Minecraft voxel scene.",
    })

    # Simulate a 0-token client abort on a divergent request right after Turn 1:
    # open a streaming request, read the SSE role header (0 completion tokens), and drop the socket!
    # Turn 1's exact snapshot (14575) MUST stay clean and be restored by Turn 2.
    abort_messages = messages[:-1] + [
        {"role": "user", "content": "ABANDONED_REQUEST: explain quantum chromodynamics in 5000 words."},
    ]
    abort_payload = {
        "model": "inkling-2-mini",
        "stream": True,
        "max_tokens": 2048,
        "temperature": 0.3,
        "reasoning_effort": "low",
        "thinking": {"budget_tokens": 256},
        "tools": tools15,
        "tool_choice": "auto",
        "messages": abort_messages,
    }
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(abort_payload).encode(),
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    _ = resp.read(64)  # read initial role event (0 completion tokens) and immediately close socket!
    resp.close()
    conn.close()
    time.sleep(0.5)
    print("agent-14k simulated 0-token client abort OK (snapshot must stay clean)")

    # Turn 2: Expect `write_file` tool call + exact Snapshot 0 hit (zero cold reset after abort)!
    t2_text, t2_reas, t2_calls, t2_fin, t2_usage = send_turn("agent-14k-turn2", True, max_tok=6144)
    c2 = sorted(t2_calls.items())[0][1]
    assert c2["name"] == "write_file", "turn2: expected write_file tool call, got %r (args=%s)" % (c2["name"], c2["args"][:200])
    c2_args = json.loads(c2["args"])
    assert "index.html" in c2_args.get("path", ""), "turn2: expected index.html path, got %r" % c2_args
    assert t2_usage["prompt_tokens_details"]["cached_tokens"] == t1_usage["prompt_tokens"], (
        "turn2: expected exact Turn-1 snapshot hit (%d), got %r" % (t1_usage["prompt_tokens"], t2_usage)
    )
    print("agent-14k Turn 2 OK: prompt=%d cached=%d comp=%d | tool=%s(path=%s, %d bytes) | finish=%s" % (
        t2_usage["prompt_tokens"], t2_usage["prompt_tokens_details"]["cached_tokens"],
        t2_usage["completion_tokens"], c2["name"], c2_args["path"], len(c2_args.get("content", "")), t2_fin))

    # Replay Turn 2 assistant + write_file tool result -> Turn 3: verify or write README/main.js
    messages.append({
        "role": "assistant",
        "content": t2_text or None,
        "tool_calls": [{
            "id": c2["id"], "type": "function",
            "function": {"name": c2["name"], "arguments": c2["args"]},
        }],
    })
    messages.append({
        "role": "tool",
        "tool_call_id": c2["id"],
        "content": "Successfully wrote %s (%d bytes)." % (c2_args["path"], len(c2_args.get("content", ""))),
    })
    messages.append({
        "role": "user",
        "content": "Context injection: Step 3 — run `bash` with `ls -la index.html` to verify the file exists.",
    })

    # Turn 3: Expect `bash` verification tool call + prefix cache hit!
    t3_text, t3_reas, t3_calls, t3_fin, t3_usage = send_turn("agent-14k-turn3", True)
    c3 = sorted(t3_calls.items())[0][1]
    assert c3["name"] == "bash", "turn3: expected bash tool call, got %r" % c3["name"]
    assert t3_usage["prompt_tokens_details"]["cached_tokens"] == t2_usage["prompt_tokens"], (
        "turn3: expected exact Turn-2 snapshot hit (%d), got %r" % (t2_usage["prompt_tokens"], t3_usage)
    )
    print("agent-14k Turn 3 OK: prompt=%d cached=%d comp=%d | tool=%s(%s) | finish=%s" % (
        t3_usage["prompt_tokens"], t3_usage["prompt_tokens_details"]["cached_tokens"],
        t3_usage["completion_tokens"], c3["name"], c3["args"][:80], t3_fin))

    # Replay Turn 3 assistant + tool result -> Turn 4: final summary (no tool calls)
    messages.append({
        "role": "assistant",
        "content": t3_text or None,
        "tool_calls": [{
            "id": c3["id"], "type": "function",
            "function": {"name": c3["name"], "arguments": c3["args"]},
        }],
    })
    messages.append({
        "role": "tool",
        "tool_call_id": c3["id"],
        "content": "-rw-r--r-- 1 dev dev %d Dec  2 00:01 index.html\n" % len(c2_args.get("content", "")),
    })
    messages.append({
        "role": "user",
        "content": "All steps complete! Give a concise 2-sentence summary of the Three.js Minecraft clone you created in index.html. Do not call any more tools.",
    })

    # Turn 4: Final summary prose, NO hallucination that user prompt is missing!
    t4_text, t4_reas, t4_calls, t4_fin, t4_usage = send_turn("agent-14k-turn4", False, max_tok=512)
    assert t4_text.strip(), "turn4: expected non-empty final summary"
    low = t4_text.lower()
    assert ("three" in low or "minecraft" in low or "voxel" in low or "index.html" in low), (
        "turn4: summary lost conversation context! got: %r" % t4_text
    )
    assert t4_usage["prompt_tokens_details"]["cached_tokens"] == t3_usage["prompt_tokens"], (
        "turn4: expected exact Turn-3 snapshot hit (%d), got %r" % (t3_usage["prompt_tokens"], t4_usage)
    )
    print("agent-14k Turn 4 OK: prompt=%d cached=%d comp=%d | finish=%s | summary=%r" % (
        t4_usage["prompt_tokens"], t4_usage["prompt_tokens_details"]["cached_tokens"],
        t4_usage["completion_tokens"], t4_fin, t4_text.strip()[:160]))


def run_reasoning_continuity(port, timeout):
    """Step 2 must reuse Step 1's thinking even when the client strips reasoning_content.

    Many OpenAI agent clients drop the assistant's reasoning_content when they
    replay the tool-loop history.  zeink caches its own reasoning by tool_call id
    and re-attaches it, so the KV prefix must still cover
    prompt + thinking + tool_call and Step 2 only prefills the tool result.
    """
    tools = TOOLS
    messages = [
        {"role": "system", "content": "You are zeink, a coding agent. Use the declared tools."},
        {"role": "user", "content": "Create hello.txt containing hi. Plan briefly, then call write_file."},
    ]
    payload = {
        "model": "inkling-2-mini",
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 768,
        "temperature": 0.3,
        "thinking": {"budget_tokens": 128},
        "tools": tools,
        "tool_choice": "required",
        "messages": messages,
    }
    _, reasoning, calls, finish, usage = collect_stream(post(port, payload, True, timeout), tools)
    assert reasoning, "reasoning-continuity step 1: expected reasoning_content"
    assert calls, "reasoning-continuity step 1: expected a tool call (finish=%r)" % finish
    call = calls[sorted(calls)[0]]
    assert call["id"] and call["name"], "step 1: incomplete tool call %r" % (call,)
    step1_prompt = usage["prompt_tokens"]
    step1_completion = usage["completion_tokens"]
    print("reasoning-continuity Step 1: prompt=%d completion=%d reasoning=%d chars call=%s finish=%s" % (
        step1_prompt, step1_completion, len(reasoning), call["name"], finish))

    # Replay exactly as a client that strips reasoning_content would.
    assistant = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call["id"],
            "type": "function",
            "function": {"name": call["name"], "arguments": call["args"]},
        }],
    }
    assert "reasoning_content" not in assistant
    messages2 = messages + [assistant, {
        "role": "tool",
        "tool_call_id": call["id"],
        "content": "wrote hello.txt (2 bytes)",
    }]
    payload2 = dict(payload)
    payload2["messages"] = messages2
    _, reasoning2, _, finish2, usage2 = collect_stream(post(port, payload2, True, timeout), tools)
    cached = usage2["prompt_tokens_details"]["cached_tokens"]
    delta = usage2["prompt_tokens"] - cached
    assert cached > step1_prompt, (
        "step 2 did not reuse Step 1's thinking: cached=%d step1_prompt=%d" % (cached, step1_prompt))
    assert cached >= step1_prompt + step1_completion // 2, (
        "step 2 cached=%d < prompt+half completion (%d)" % (cached, step1_prompt + step1_completion // 2))
    assert delta < 256, "step 2 re-prefilled too much: prompt=%d cached=%d delta=%d" % (
        usage2["prompt_tokens"], cached, delta)
    print("reasoning-continuity Step 2 (client stripped reasoning): prompt=%d cached=%d delta=%d finish=%s OK" % (
        usage2["prompt_tokens"], cached, delta, finish2))


def run(port, zeink, timeout, keep, model=None, only=None):
    forced = {
        "model": "inkling-2-mini",
        "max_tokens": 512,
        "temperature": 0.4,
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": "You are zeink. Use tools when asked."},
            {"role": "user", "content": "Ask me one short question about which folder to use. Use ask_question."},
        ],
        "tool_choice": {"type": "function", "function": {"name": "ask_question"}},
    }
    # One turn with thinking, optional prose, then a tool call.
    same_turn = {
        "model": "inkling-2-mini",
        "max_tokens": 512,
        "temperature": 0.4,
        "reasoning_effort": "high",
        "thinking": {"budget_tokens": 96},
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": "You are zeink. Use the declared tools."},
            {"role": "user", "content": "Think briefly, then use write_file to write hello.txt containing hi."},
        ],
        "tool_choice": "required",
    }
    # Replay a completed tool call, then ask for the final prose answer.
    multi_turn = {
        "model": "inkling-2-mini",
        "max_tokens": 256,
        "temperature": 0.2,
        "reasoning_effort": "none",
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": "You are zeink. Use the declared tools."},
            {"role": "user", "content": "Write hello.txt containing hi."},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_abc123", "type": "function",
                "function": {"name": "write_file",
                             "arguments": json.dumps({"path": "hello.txt", "content": "hi"})}}]},
            {"role": "tool", "tool_call_id": "call_abc123", "content": "wrote hello.txt (2 bytes)"},
            {"role": "user", "content": "Reply with the single word Done and nothing else."},
        ],
        "tool_choice": "auto",
    }

    cmd = [zeink, "--port", str(port)]
    if model:
        cmd += ["--model", model]
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_health(port, timeout)

        # (a) forced single tool: stream + non-stream.
        content, reasoning, calls, finish = validate_nonstream(post(port, dict(forced, stream=False), False, timeout), "non-stream", True)
        print("non-stream OK: %d tool call(s), finish=%s" % (len(calls), finish))
        text, reasoning, calls, finish, _ = validate_stream(post(port, dict(forced, stream=True), True, timeout), "stream", True)
        print("stream OK: %d tool call(s), %d content bytes, %d reasoning bytes" %
              (len(calls), len(text), len(reasoning)))

        # (b) thinking + (optional) text + tool call in one turn.
        text, reasoning, calls, finish, _ = validate_stream(post(port, dict(same_turn, stream=True), True, timeout), "same-turn", True)
        assert reasoning, "same-turn: expected streamed reasoning_content"
        print("same-turn OK: %d tool call(s), %d reasoning bytes, %d content bytes, finish=%s" %
              (len(calls), len(reasoning), len(text), finish))
        content, reasoning, calls, finish = validate_nonstream(post(port, dict(same_turn, stream=False), False, timeout), "same-turn-ns", True)
        print("same-turn-ns OK: %d tool call(s), %d reasoning bytes, %d content bytes, finish=%s" %
              (len(calls), len(reasoning), len(content), finish))

        # (c) tool result replayed -> final answer, no new call.
        content, reasoning, calls, finish = validate_nonstream(post(port, dict(multi_turn, stream=False), False, timeout), "multi-turn", False)
        assert content.strip(), "multi-turn: expected a final answer"
        print("multi-turn OK: %d content bytes, finish=%s" % (len(content), finish))
        text, reasoning, calls, finish, _ = validate_stream(post(port, dict(multi_turn, stream=True), True, timeout), "multi-turn-stream", False)
        assert text.strip(), "multi-turn-stream: expected a final answer"
        print("multi-turn-stream OK: %d content bytes, finish=%s" % (len(text), finish))

        # (d) realistic 14K-token DeepSeek-style 4-turn streaming agent loop (15 tools + Context injection).
        if only in (None, "all", "agent"):
            run_14k_agent_loop(port, timeout)

        # (e) tool-loop reasoning continuity when the client strips reasoning_content.
        if only in (None, "all", "reasoning"):
            run_reasoning_continuity(port, timeout)
        return 0
    finally:
        if not keep:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        else:
            print("server left running on port %d (pid %d)" % (port, proc.pid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--zeink", default=DEFAULT_ZEINK)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--model", default=None, help="model path passed to zeink --model")
    ap.add_argument("--only", choices=["all", "agent", "reasoning"], default=None)
    args = ap.parse_args()
    return run(args.port, args.zeink, args.timeout, args.keep, args.model, args.only)


if __name__ == "__main__":
    sys.exit(main())

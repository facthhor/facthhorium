"""The Qwen4 backend's relay and launch settings (FACTHHORIUM_MODEL=qwen4), against a fake Super ROC on a loopback
port: no GPU, no container. Run: python3 tests/superroc_relay_check.py"""
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = tempfile.mkdtemp()
os.environ["FACTHHORIUM_LOG_DIR"] = LOGS
os.environ["FACTHHORIUM_MODEL"] = "qwen4"
os.environ["FACTHHORIUM_CACHE_DISK_DIR"] = str(Path(LOGS, "disk-tier"))
os.environ["RATIO_SLOT_DIR"] = str(Path(LOGS, "slots"))
os.environ.pop("FACTHHORIUM_CACHE_DISK", None)
for name in ("FACTHHORIUM_PRESET", "FACTHHORIUM_LORA", "FACTHHORIUM_CONTEXT", "FACTHHORIUM_KV"):
    os.environ.pop(name, None)
sys.path.insert(0, str(ROOT))
import server  # noqa: E402
import superroc  # noqa: E402

FAILURES = []


def check(name, got, want):
    ok = got == want
    print(("ok  " if ok else "FAIL"), name, "" if ok else f"got {got!r}, want {want!r}")
    if not ok:
        FAILURES.append(name)


def sse(events):
    return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"


STREAM = sse([
    {"choices": [{"delta": {"role": "assistant"}, "index": 0}]},
    {"choices": [{"delta": {"reasoning_content": "Adding."}, "index": 0}]},
    {"choices": [{"delta": {"content": "42"}, "index": 0}]},
    {"choices": [{"delta": {}, "finish_reason": "stop", "index": 0}]},
    {"choices": [], "usage": {"prompt_tokens": 1200, "completion_tokens": 9,
                              "prompt_tokens_details": {"cached_tokens": 1000}}},
])
OVERFLOW = json.dumps({"error": {"message": "prompt has 230000 tokens but the context is 225280; increase --context "
                                 "or shorten the conversation", "type": "invalid_request_error",
                                 "code": "context_length_exceeded"}}).encode()
INVALID = json.dumps({"error": {"message": "bad image", "type": "invalid_request_error",
                                "code": "invalid_prompt"}}).encode()


class FakeSuperRoc:
    def __init__(self):
        self.requests = []
        self.reply = None

    async def handle(self, reader, writer):
        header = await reader.readuntil(b"\r\n\r\n")
        sizes = [l for l in header.split(b"\r\n") if l.lower().startswith(b"content-length:")]
        body = await reader.readexactly(int(sizes[0].split(b":")[1])) if sizes else b""
        self.requests.append((header.split(b"\r\n", 1)[0], body))
        writer.write(self.reply)
        await writer.drain()
        writer.close()


def response(status, body, content_type=b"application/json", length=True):
    head = b"HTTP/1.1 %d X\r\nContent-Type: %s\r\n" % (status, content_type)
    if length:
        head += b"Content-Length: %d\r\n" % len(body)
    return head + b"Connection: close\r\n\r\n" + body


async def ask(port, method, route, payload=None):
    body = json.dumps(payload).encode() if payload is not None else b""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"{method} {route} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                 f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    await writer.drain()
    answer = await reader.read()
    writer.close()
    head, _, rest = answer.partition(b"\r\n\r\n")
    return int(head.split(b" ", 2)[1]), rest


async def relay_checks():
    fake = FakeSuperRoc()
    engine = await asyncio.start_server(fake.handle, "127.0.0.1", 0)
    path = f"tcp:127.0.0.1:{engine.sockets[0].getsockname()[1]}"
    front = await asyncio.start_server(lambda r, w: server.relay(path, r, w), "127.0.0.1", 0)
    port = front.sockets[0].getsockname()[1]
    chat = {"model": "qwen4-35b-a3b", "stream": True, "messages": [{"role": "user", "content": "17+25?"}]}

    server.mark_run_start()
    fake.reply = response(200, STREAM, b"text/event-stream", length=False)
    status, body = await ask(port, "POST", "/v1/chat/completions", chat)
    check("stream: 200", status, 200)
    check("stream: asked in HTTP/1.0 (close-delimited SSE)", fake.requests[-1][0].endswith(b"HTTP/1.0"), True)
    check("stream: every event reaches the client", body.replace(b": keepalive\n\n", b""), STREAM)
    log = Path(LOGS, "llama-server.log").read_text(encoding="utf-8")
    check("stream: run header names Super ROC", "engine=facthhorium@superroc drafter=mtp-d2" in log, True)
    check("stream: speed line counts only the uncached prompt", "/ 200 tokens (prompt)" in log, True)
    check("stream: context after the reply", "n_tokens = 1209" in log, True)

    fake.reply = response(400, OVERFLOW)
    status, body = await ask(port, "POST", "/v1/chat/completions", dict(chat, stream=False))
    error = json.loads(body)["error"]
    check("overflow: 400", status, 400)
    check("overflow: llama.cpp's words (Pi compacts)", error["message"].startswith(
        "the request exceeds the available context size: Super ROC: prompt has 230000 tokens"), True)
    check("overflow: type", error["type"], "exceed_context_size_error")

    fake.reply = response(400, INVALID)
    status, body = await ask(port, "POST", "/v1/chat/completions", chat)
    check("other 400 passes through unchanged", (status, body), (400, INVALID))

    final = {"content": "\n", "stop": True, "tokens_predicted": 1, "tokens_evaluated": 29244}
    fake.reply = response(200, b"data: " + json.dumps(final).encode() + b"\n\n", b"text/event-stream")
    status, _ = await ask(port, "POST", "/completion", {"prompt": [1, 2, 3], "n_predict": 0, "stream": True})
    check("completion (h0t prefill, one SSE event): the context the engine holds", (status, server._SLOTS["context"]),
          (200, 29245))
    fake.reply = response(200, json.dumps(dict(final, tokens_evaluated=500)).encode())
    status, _ = await ask(port, "POST", "/completion", {"prompt": "x", "n_predict": 0})
    check("completion (plain): the context the engine holds", (status, server._SLOTS["context"]), (200, 501))
    before = len(fake.requests)
    slots = Path(LOGS, "slots")
    check("slot: the disk tier is on by default, in the test's folder",
          server.DISK_TIER is not None and server.DISK_TIER[0] == Path(LOGS, "disk-tier"), True)
    status, body = await ask(port, "POST", "/slots/0?action=save", {"filename": "y.bin", "in_place": True})
    saved = json.loads(body)
    check("slot save: 200, never in place, kept by the disk tier",
          (status, saved.get("in_place"), saved.get("kept")), (200, False, "disk-tier"))
    check("slot save: n_saved is the context after the last reply", saved.get("n_saved"), server._SLOTS["context"])
    marker = json.loads((slots / "y.bin").read_text())
    check("slot save: a marker file in the slot folder", (marker["format"], marker["tokens"]),
          (server.MARKER_FORMAT, saved.get("n_saved")))
    status, body = await ask(port, "POST", "/slots/0?action=restore", {"filename": "y.bin"})
    check("slot restore: n_restored from the marker", (status, json.loads(body).get("n_restored")),
          (200, saved.get("n_saved")))
    (slots / "llama.bin").write_bytes(b"\x01\x02\x03\x04 llama-server state")
    status, _ = await ask(port, "POST", "/slots/0?action=restore", {"filename": "llama.bin"})
    check("slot restore: another engine's file is refused", status, 400)
    status, _ = await ask(port, "POST", "/slots/0?action=restore", {"filename": "missing.bin"})
    check("slot restore: a missing file is 404", status, 404)
    status, _ = await ask(port, "POST", "/slots/0?action=save", {"filename": "../escape.bin"})
    check("slot save: a path is refused", status, 400)
    status, _ = await ask(port, "POST", "/slots/0?action=park", {})
    check("slot park: 501", status, 501)
    tier, server.DISK_TIER = server.DISK_TIER, None
    try:
        for action in ("save", "restore"):
            status, _ = await ask(port, "POST", f"/slots/0?action={action}", {"filename": "y.bin"})
            check(f"slot {action} with the disk tier off: 501", status, 501)
    finally:
        server.DISK_TIER = tier
    check("slot actions never reach the engine", len(fake.requests), before)

    fake.reply = response(200, b'{"data":[{"id":"qwen4-35b-a3b"}]}')
    status, body = await ask(port, "GET", "/v1/models")
    check("GET /v1/models passes through", (status, json.loads(body)["data"][0]["id"]), (200, "qwen4-35b-a3b"))
    front.close()
    engine.close()


def settings_checks():
    base = {"FACTHHORIUM_MODEL": "qwen4"}
    s = superroc.read_settings(base)
    check("defaults", (s["kv"], s["context"], s["draft_depth"], s["vision"], s["prefill_chunk"], s["effort"]),
          ("q8", 307200, 2, "on", 4096, "high"))
    check("default weights: GSQ", (s["weights"], s["preset"]), ("gsq-iq3xxs", "qwen4-gsq-iq3xxs-q8"))
    ud = superroc.read_settings(dict(base, FACTHHORIUM_WEIGHTS="ud-iq4xs"))
    check("ud weights: their own tested context", (ud["preset"], ud["context"]), ("qwen4-ud-iq4xs-q8", 225280))
    check("the model's native window is accepted",
          superroc.read_settings(dict(base, FACTHHORIUM_CONTEXT="1048576"))["context"], 1048576)
    gsq = superroc.read_settings(dict(base, FACTHHORIUM_WEIGHTS="gsq-iq3xxs"))
    check("gsq weights: preset and file", (gsq["preset"], superroc.run_tags(gsq)[0]),
          ("qwen4-gsq-iq3xxs-q8", "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"))
    check("f16 default context", superroc.read_settings(dict(base, FACTHHORIUM_KV="f16"))["context"], 65536)
    check("one session: own KV, no pool", (s["sessions"], s["kv_shared"]), (1, "off"))
    two = superroc.read_settings(dict(base, FACTHHORIUM_SESSIONS="2"))
    check("two sessions share one KV pool by default", (two["sessions"], two["kv_shared"]), (2, "on"))
    check("the pool can be turned off",
          superroc.read_settings(dict(base, FACTHHORIUM_SESSIONS="2", FACTHHORIUM_KV_SHARED="off"))["kv_shared"], "off")
    small = superroc.read_settings(dict(base, FACTHHORIUM_CONTEXT="8192"))
    check("small context: default output limit fits", (small["context"], small["max_tokens"]), (8192, 4096))
    for env in ({"FACTHHORIUM_KV": "q4"}, {"FACTHHORIUM_CONTEXT": "1048577"}, {"FACTHHORIUM_DRAFT_DEPTH": "5"},
                {"FACTHHORIUM_PREFILL_CHUNK": "3000"},
                {"FACTHHORIUM_CONTEXT": "8192", "FACTHHORIUM_MAX_TOKENS": "8192"}, {"FACTHHORIUM_REASONING": "max"},
                {"FACTHHORIUM_LORA": "x.gguf"}, {"FACTHHORIUM_PRESET": "xs-q8"},
                {"FACTHHORIUM_WEIGHTS": "exl3"}, {"FACTHHORIUM_SESSIONS": "5"}, {"FACTHHORIUM_KV_SHARED": "1"}):
        try:
            superroc.read_settings(dict(base, **env))
            check(f"refused {env}", "accepted", "SystemExit")
        except SystemExit:
            check(f"refused {env}", "SystemExit", "SystemExit")

    with tempfile.TemporaryDirectory() as tmp:
        real = Path(tmp, "store")
        real.mkdir()
        params = Path(tmp, "parameter")
        params.mkdir()
        rels = [*superroc.SHARED_FILES.values(), *(r for w in superroc.WEIGHTS.values() for r in w.values())]
        for rel in rels:
            (real / Path(rel).name).write_bytes(b"")
            (params / Path(rel).name).symlink_to(real / Path(rel).name)
        # the GSQ build reads Unsloth's n-gram table: parameter/ links it under the GSQ shard-2 name
        gsq_table = params / Path(superroc.WEIGHTS["gsq-iq3xxs"]["table"]).name
        gsq_table.unlink()
        gsq_table.symlink_to(real / Path(superroc.WEIGHTS["ud-iq4xs"]["table"]).name)
        (real / "superroc").write_bytes(b"")
        old_root = superroc.ROOT
        superroc.ROOT = Path(tmp)
        try:
            env = {"FACTHHORIUM_SUPERROC_BIN": str(real / "superroc"), "FACTHHORIUM_CACHE_DISK": "off"}
            command = superroc.engine_command(superroc.read_settings(base), "qwen4-35b-a3b", 9999, env)
            text = " ".join(command)
            cache_env = dict(env, FACTHHORIUM_CACHE_DISK="auto", FACTHHORIUM_CACHE_DISK_DIR=str(Path(tmp) / "cache"))
            check("disk cache: on by default, 12 GiB disk and 0.5 GiB RAM, whatever the locked-memory limit",
                  superroc.cache_disk(cache_env)[0][1:], (12 * 2**30, 2**29))
            check("disk cache: FACTHHORIUM_CACHE_DISK=off turns it off",
                  superroc.cache_disk(dict(cache_env, FACTHHORIUM_CACHE_DISK="off"))[0], None)
            on = " ".join(superroc.engine_command(superroc.read_settings(base), "m", 1, cache_env))
            check("command: with the tier on, the cache is mounted read-write, 0.5 GiB RAM, no ulimit",
                  all(f in on for f in (f"{Path(tmp) / 'cache'}:/cache:rw",
                      "--cache-disk /cache --cache-disk-bytes 12884901888", "--cache-ram-bytes 536870912"))
                  and "--ulimit" not in on, True)
            check("command: without it, the 32 MiB RAM cap and no disk", "--cache-disk" not in text
                  and f"--cache-ram-bytes {superroc.CACHE_RAM_BYTES}" in text, True)
            check("command: Q8 KV switch", "FACTHHORIUM_KV_Q8=1" in command, True)
            check("command: v0.6 switches", all(f in command for f in (
                "SUPERROC_RECIPE=family", "FACTHHORIUM_MTP_SAMPLED_LIVE=1", "FACTHHORIUM_IQ_F16=1",
                "SUPERROC_FN_KQ_EXPERTS=0", "LFN_PREFILL_CHUNK=4096")), True)
            check("command: v0.7 switch (dense projections on the F16 route)",
                  "SUPERROC_FN_KQ_DENSE=1" in command, True)
            check("command: v0.6.1 switches (reply realignment, 200 MiB 8-way n-gram row cache)", all(f in command for f in (
                "FACTHHORIUM_REALIGN_REPLY=1", "FACTHHORIUM_NGRAM_CACHE_MIB=200", "FACTHHORIUM_NGRAM_CACHE_WAYS=8",
                "LFN_MTP_P_MIN=0.7")), True)
            check("command: mounts real paths, not the symlinks", f"{real}/mtp-Qwen4-35B-A3B-Q8_0-1207.gguf:" in text, True)
            paths = superroc.files(superroc.read_settings(base))
            check("command: both shards in /models",
                  all(f"/models/{Path(paths[k]).name}:ro" in text for k in ("model", "table")), True)
            gsq_text = " ".join(superroc.engine_command(
                superroc.read_settings(dict(base, FACTHHORIUM_WEIGHTS="gsq-iq3xxs")), "m", 1, env))
            check("gsq: Unsloth's table mounted under the GSQ shard-2 name",
                  f"{real}/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf:"
                  "/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf:ro" in gsq_text, True)
            ud_command = superroc.engine_command(
                superroc.read_settings(dict(base, FACTHHORIUM_WEIGHTS="ud-iq4xs")), "m", 1, env)
            check("ud: keeps the Q8_1 expert tiles (F16 route untested there)",
                  any(f.startswith("FACTHHORIUM_IQ_F16") for f in ud_command), False)
            check("gsq: its own shard 1", "/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf:ro" in gsq_text
                  and "-m /models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" in gsq_text, True)
            check("command: MTP depth 2", "--draft-tokens 2" in text and "--speculative mtp" in text, True)
            check("command: context and port", "--context 307200" in text and "-p 9999" in text, True)
            lean = superroc.engine_command(superroc.read_settings(dict(base, FACTHHORIUM_VISION="off",
                                                                        FACTHHORIUM_DRAFT_DEPTH="0",
                                                                        FACTHHORIUM_KV="f16")), "m", 1, env)
            text = " ".join(lean)
            check("vision off: no projector", "--mmproj" in text or "mmproj-" in text, False)
            check("depth 0: MTP off, no head mounted", "--speculative off" in text and "mtp-" not in text, True)
            check("f16: no Q8 switch", "FACTHHORIUM_KV_Q8=1" in lean, False)
            fp4 = superroc.engine_command(superroc.read_settings(dict(base, FACTHHORIUM_KV="fp4")), "m", 1, env)
            check("fp4: FP4 switch, no Q8 switch, its tested context",
                  ("FACTHHORIUM_KV_FP4=1" in fp4, "FACTHHORIUM_KV_Q8=1" in fp4, "--context 512000" in " ".join(fp4)),
                  (True, False, True))
            try:
                superroc.read_settings(dict(base, FACTHHORIUM_WEIGHTS="ud-iq4xs", FACTHHORIUM_KV="fp4"))
                check("fp4 refused on untested weights", False, True)
            except SystemExit:
                check("fp4 refused on untested weights", True, True)
            check("one session: no pool switch", "FACTHHORIUM_KV_SHARED=1" in command, False)
            pooled = superroc.engine_command(superroc.read_settings(dict(base, FACTHHORIUM_SESSIONS="2")), "m", 1, env)
            check("two sessions: pool switch, --sessions 2, the pool as --context",
                  ("FACTHHORIUM_KV_SHARED=1" in pooled, "--sessions 2" in " ".join(pooled),
                   "--context 307200" in " ".join(pooled)), (True, True, True))
            (params / Path(paths["table"]).name).unlink()
            try:
                superroc.engine_command(superroc.read_settings(base), "m", 1, env)
                check("missing n-gram table refused", "accepted", "SystemExit")
            except SystemExit:
                check("missing n-gram table refused", "SystemExit", "SystemExit")
        finally:
            superroc.ROOT = old_root


settings_checks()
asyncio.run(relay_checks())
print(f"{len(FAILURES)} failure(s)")
sys.exit(1 if FAILURES else 0)

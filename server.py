"""g0lden (named Facthhorium until v0.6.2): start the engine (Loom for Inkling 2 Mini, Super ROC for Qwen4) and open the llama-swap upstream port once the
model is ready."""
import asyncio
import contextlib
import ctypes
from datetime import datetime
import errno
import hashlib
import http.client
import json
import math
import os
import re
import shutil
from pathlib import Path
import signal
import socket
import sys
import tempfile
import time

# g0lden is this engine's name since v0.6.2 (it was Facthhorium). Its settings keep their FACTHHORIUM_
# names; a G0LDEN_ setting is read as the FACTHHORIUM_ one it names, and an explicit FACTHHORIUM_ wins.
for _key, _value in list(os.environ.items()):
    if _key.startswith("G0LDEN_"):
        os.environ.setdefault("FACTHHORIUM_" + _key[len("G0LDEN_"):], _value)

ROOT = Path(__file__).resolve().parent
MODEL_CARD = ROOT / "facthhorium.json"

# Settings, read from the environment (see README, "Settings"):
#   FACTHHORIUM_MODEL        inkling (default: Inkling 2 Mini on Loom) or qwen4 (Qwen4-35B-A3B on Super ROC; its
#                            settings are in superroc.py and the README, "Qwen4 on Super ROC").
#   FACTHHORIUM_PRESET       target weights, KV cache and drafter: km-q8 (default) or xs-q8 with the DFlash2
#                            drafter; km-q8-dspark, xs-q8-dspark, xl-q8, km-f16, xl-f16 or xs-f16 with DSpark.
#                            km, xl and xs are accepted for km-q8, xl-q8 and xs-q8.
#   FACTHHORIUM_CONTEXT      context cap in tokens; default: the preset's, the largest tested on 32 GB.
#   FACTHHORIUM_VISION       on (default) or off; off serves text only and never loads the image projector.
#   FACTHHORIUM_DRAFT_DEPTH  DSpark presets: draft depth 0 to 3 (default 3), 0 turns the drafter off.
#                            DFlash2 presets: 7 only (its compiled verify stages are the tested path).
#   FACTHHORIUM_MAX_TOKENS   default output limit per request (default 4096).
#   FACTHHORIUM_LORA         a llama.cpp LoRA adapter GGUF (path, relative to this directory or absolute);
#                            merged once into a copy of the preset's target weights (tools/lora_merge.py);
#                            works with every preset (XS: its Q6_K/Q5_K attention tensors become Q8_0).
#   FACTHHORIUM_LORA_SCALE   adapter scale, as llama.cpp --lora-scaled (default 1).
PRESET_ALIASES = {"km": "km-q8", "xl": "xl-q8", "xs": "xs-q8"}
MAX_CONTEXT = 1048576  # the model's own context window


def drafter_kind(card, preset):
    """"dflash2" when the preset's drafter is the DFlash2 draft model, else "dspark"."""
    with contextlib.suppress(KeyError, TypeError, IndexError):
        variant = card["variants"][card["presets"][preset]["variant"]]
        if "DFlash2" in variant["services"]["chat"]["parameters"]["draft"]["files"][0]["path"]:
            return "dflash2"
    return "dspark"


def read_settings(card, environ):
    """Validate the environment against the card; exit with a readable message on a bad value."""
    presets = card["presets"]
    preset = environ.get("FACTHHORIUM_PRESET", "km-q8").strip().lower() or "km-q8"
    preset = PRESET_ALIASES.get(preset, preset)
    if preset not in presets:
        raise SystemExit(f"FACTHHORIUM_PRESET={preset!r} is not a preset; choose one of {', '.join(presets)}")
    execution = presets[preset]["execution"]

    def integer(name, default, low, high):
        raw = environ.get(name, "").strip().replace("_", "")
        if not raw:
            return default
        if not raw.isdigit() or not low <= int(raw) <= high:
            raise SystemExit(f"{name}={environ[name]!r} must be an integer from {low} to {high}")
        return int(raw)

    vision = environ.get("FACTHHORIUM_VISION", "on").strip().lower() or "on"
    if vision not in ("on", "off"):
        raise SystemExit(f"FACTHHORIUM_VISION={environ['FACTHHORIUM_VISION']!r} must be on or off")
    max_tokens = integer("FACTHHORIUM_MAX_TOKENS", execution["max_tokens"], 1, MAX_CONTEXT - 1)
    context = integer("FACTHHORIUM_CONTEXT", execution["context_capacity"], max_tokens + 1, MAX_CONTEXT)
    if drafter_kind(card, preset) == "dflash2":
        # DFlash2 proposes 7 tokens per step through compiled 8- and 4-row verify stages; other depths are untested.
        depth = integer("FACTHHORIUM_DRAFT_DEPTH", execution.get("draft_depth", 7), 7, 7)
    else:
        # Depths 0-3 verify spans of up to 4 tokens with the kernels this release tested; 4-7 take another path.
        depth = integer("FACTHHORIUM_DRAFT_DEPTH", execution.get("draft_depth", 0), 0, 3)
    return {
        "preset": preset,
        "service": presets[preset]["service"] if vision == "on" else "text",
        "context": context,
        "tested_context": execution["context_capacity"],
        "vision": vision,
        "draft_depth": depth,
        "max_tokens": max_tokens,
    }


# BF16 originals of the attention projections (tools/fetch_tensors.py). The target GGUFs store those
# tensors as Q8_0; an adapter is merged into the BF16 values, or re-quantizing would round it away.
LORA_SOURCE = ROOT / "parameter" / "Inkling-2-Mini-attn-BF16.gguf"
LORA_MERGE_VERSION = 1


def lora_plan(card, settings, environ):
    """Where the merged weights and the derived card for FACTHHORIUM_LORA live; None without an adapter."""
    raw = environ.get("FACTHHORIUM_LORA", "").strip()
    if not raw:
        return None
    adapter = Path(raw).expanduser()
    adapter = adapter if adapter.is_absolute() else ROOT / adapter
    if not adapter.is_file():
        raise SystemExit(f"FACTHHORIUM_LORA={raw!r}: no such file")
    scale_raw = environ.get("FACTHHORIUM_LORA_SCALE", "").strip() or "1"
    try:
        scale = float(scale_raw)
    except ValueError:
        scale = math.nan
    if not (math.isfinite(scale) and 0 < scale <= 4):
        raise SystemExit(f"FACTHHORIUM_LORA_SCALE={scale_raw!r} must be a number above 0 and at most 4")
    variant = card["presets"][settings["preset"]]["variant"]
    base_rel = card["variants"][variant]["services"]["chat"]["parameters"]["model"]["files"][0]["path"]
    base = ROOT / base_rel
    if not base.is_file():
        raise SystemExit(f"FACTHHORIUM_LORA needs the target weights {base_rel}")
    # UD-IQ4_XS keeps some attention tensors as Q6_K/Q5_K and converts them to Q8_0 when it loads; with an
    # adapter they are written as Q8_0 in the merged file and read with the K_M weight policy (*-lora.loom).
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import lora_merge
    except ImportError as exc:
        raise SystemExit(f"FACTHHORIUM_LORA needs numpy to merge the adapter: {exc}")
    import xsquant
    types = lora_merge.Gguf(base).tensors
    retype = {name: fmt for name, fmt in xsquant.XS_PREP.items()
              if name in types and types[name][1] in (lora_merge.Q5_K, lora_merge.Q6_K)}
    digest = hashlib.sha256()
    digest.update(hashlib.sha256(adapter.read_bytes()).digest())
    stat = base.stat()
    digest.update(f"{base.name}|{stat.st_size}|{stat.st_mtime_ns}|{scale!r}|{LORA_MERGE_VERSION}".encode())
    if retype:
        digest.update(b"|retyped-q8_0")
    key = digest.hexdigest()[:10]
    tag = "" if scale == 1 else f"@{scale:g}"
    merged_rel = f"parameter/{Path(base_rel).stem}+{adapter.stem}{tag}-{key}.gguf"
    return {"adapter": adapter, "scale": scale, "variant": variant, "base": base, "merged_rel": merged_rel, "retype": retype,
            "merged": ROOT / merged_rel, "card": ROOT / f"facthhorium-lora-{key}.json"}


def prepare_lora(card, plan):
    """Merge the adapter once (seconds) and write the derived card that points the target at the result."""
    if not plan["merged"].is_file():
        if not LORA_SOURCE.is_file():
            raise SystemExit(f"FACTHHORIUM_LORA needs {LORA_SOURCE.relative_to(ROOT)} once (about 0.9 GB): "
                             f"run python3 tools/fetch_tensors.py")
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import lora_merge
        except ImportError as exc:
            raise SystemExit(f"FACTHHORIUM_LORA needs numpy to merge the adapter: {exc}")
        lora_merge.merge(plan["base"], plan["adapter"], plan["merged"], LORA_SOURCE, plan["scale"],
                         log=lambda line: print(f"facthhorium: {line}", file=sys.stderr, flush=True),
                         retype=plan["retype"])
    derived = json.loads(json.dumps(card))
    for service in derived["variants"][plan["variant"]]["services"].values():
        service["parameters"]["model"]["files"] = [{"path": plan["merged_rel"], "format": "gguf"}]
        if plan["retype"]:
            for name in service["programs"]:
                prep = derived["programs"][name]["inputs"][0]
                if "weights-xs.loom" in prep["data"]:
                    twin = prep["path"][:-len(".loom")] + "-lora.loom"
                    if not (ROOT / twin).is_file():
                        raise SystemExit(f"FACTHHORIUM_LORA with {plan['base'].name} needs {twin}")
                    prep["path"] = twin
                    prep["data"] = ["weights.loom" if d == "weights-xs.loom" else d for d in prep["data"]]
    text = json.dumps(derived, indent=2) + "\n"
    if not plan["card"].is_file() or plan["card"].read_text(encoding="utf-8") != text:
        partial = plan["card"].with_name(plan["card"].name + ".partial")
        partial.write_text(text, encoding="utf-8")
        partial.replace(plan["card"])


def deployment(settings):
    """The Loom deployment document: the card's preset plus the settings that override it."""
    card = LORA["card"] if LORA else MODEL_CARD
    return {
        "name": MODEL_ID,
        "model": {"path": str(card), "preset": settings["preset"], "service": settings["service"]},
        "definition": {
            "kind": "text",
            "context_capacity": settings["context"],
            "max_tokens": settings["max_tokens"],
            "draft_depth": settings["draft_depth"],
        },
    }


def card_run_tags(card, settings):
    """The target GGUF name, drafter tag and a settings note for the run header."""
    weights = "Inkling-2-Mini.gguf"
    with contextlib.suppress(KeyError, TypeError, IndexError):
        chosen = card["presets"][settings["preset"]]
        parameters = card["variants"][chosen["variant"]]["services"]["chat"]["parameters"]
        weights = Path(parameters["model"]["files"][0]["path"]).name
    if LORA:
        weights = LORA["merged"].name
    drafter = (f"{drafter_kind(card, settings['preset'])}-d{settings['draft_depth']}"
               if settings["draft_depth"] > 0 else "none")
    kv = "Q8" if "-q8" in settings["preset"] else "FP16"
    note = (f"preset {settings['preset']}, {kv} global KV, vision {settings['vision']}, "
            f"max_tokens {settings['max_tokens']}")
    if LORA:
        note += f", lora {LORA['adapter'].stem} x{LORA['scale']:g}"
    return weights, drafter, note


BACKEND = os.environ.get("FACTHHORIUM_MODEL", "inkling").strip().lower() or "inkling"
if BACKEND not in ("inkling", "qwen4"):
    raise SystemExit(f"FACTHHORIUM_MODEL={BACKEND!r} must be inkling or qwen4")
QWEN4 = BACKEND == "qwen4"
ENGINE = "superroc" if QWEN4 else "loom"
CARD = json.loads(MODEL_CARD.read_text(encoding="utf-8"))
if QWEN4:
    import superroc
    MODEL_ID = os.environ.get("RATI0_LOOM_MODEL_ID") or superroc.MODEL_ID
    SETTINGS = superroc.read_settings(os.environ)
    LORA = None
    WEIGHTS, DRAFTER, SETTINGS_NOTE = superroc.run_tags(SETTINGS)
else:
    # The served model name: the card's id unless the launcher sets another (llama-swap routes on it).
    MODEL_ID = os.environ.get("RATI0_LOOM_MODEL_ID") or CARD["model"]["id"]
    SETTINGS = read_settings(CARD, os.environ)
    LORA = lora_plan(CARD, SETTINGS, os.environ)
    # The weights' real path, so llama_log.rs names the model the way it names a
    # llama.cpp run: its `-m` stem, read from the card (Inkling-2-Mini-UD-Q4_K_M).
    WEIGHTS, DRAFTER, SETTINGS_NOTE = card_run_tags(CARD, SETTINGS)

# rati0's decode-speed card reads llama-server.log. Loom does not write it, so
# the relay appends one request's timing there per completion, in llama.cpp's
# own line shapes. See llama_log.rs:151.
LOG_DIR = Path(os.environ.get("FACTHHORIUM_LOG_DIR", ROOT / "logs"))
LOG_PATH = str(LOG_DIR / "llama-server.log")

# loom-serve's own stderr goes here. The relay used to discard it (bare
# `except: pass`), so when Loom terminated a generation the reason was lost and
# llama-swap only saw a bare "upstream disconnection". This file records why:
# capacity/context errors, "terminated", and other fatal messages.
LOOM_LOG_PATH = str(LOG_DIR / "facthhorium-loom-serve.log")
# Super ROC's output (the Qwen4 backend) goes here.
SUPERROC_LOG_PATH = str(LOG_DIR / "facthhorium-superroc.log")

LOG_DIR.mkdir(parents=True, exist_ok=True)


def rotate_log(path, max_bytes=10 * 1024 * 1024):
    """At start, a log over 10 MB moves to .1 (and .1 to .2): at most ~30 MB
    kept. Every writer appends (the relay reopens per line), so nothing is
    lost; rati0's reader starts over when the file is shorter than its offset."""
    with contextlib.suppress(OSError):
        if os.path.getsize(path) <= max_bytes:
            return
        if os.path.exists(path + ".1"):
            os.replace(path + ".1", path + ".2")
        os.replace(path, path + ".1")


for _log in (LOG_PATH, LOOM_LOG_PATH, SUPERROC_LOG_PATH):
    rotate_log(_log)

# Per-process bookkeeping: the run's epoch base (for the relative timestamps)
# and a task counter. Token counts are snapshotted per request, not shared, so
# concurrent relays and health checks cannot clobber each other's baseline.
_SPEED = {"base": 0.0, "task": 0}


REQUEST_BODY_BYTES = 32 * 1024 * 1024
SSE_KEEPALIVE_SECONDS = 15


def relative_time():
    """Seconds since the run's start, as llama.cpp's `min.sec.ms.us` field."""
    elapsed = max(0.0, time.time() - _SPEED["base"])
    minutes = int(elapsed // 60)
    rem = elapsed - minutes * 60
    secs = int(rem)
    millis = int((rem - secs) * 1000)
    micros = int(((rem - secs) * 1000 - millis) * 1000)
    return f"{minutes}.{secs:02d}.{millis:03d}.{micros:03d}"


def record_speed(prompt_tokens, gen_tokens, started, first_token, last_token, cached_tokens=0):
    # The first generated token ends prefill. Only subsequent tokens have
    # measured decode intervals. Keep total context based on the full usage.
    # The prompt line counts only the tokens prefilled this request, as
    # llama.cpp's does: tokens the prefix cache already held took no work.
    prompt_ms = (first_token - started) * 1000.0
    gen_ms = (last_token - first_token) * 1000.0
    _SPEED["task"] += 1
    task = _SPEED["task"]
    rel = relative_time()
    ctx = prompt_tokens + gen_tokens
    processed = max(0, prompt_tokens - max(0, cached_tokens))
    line = (
        f"{rel} I slot print_timing: id  0 | task {task} | prompt eval time = {prompt_ms:.2f} ms / {processed} tokens (prompt)\n"
        f"{rel} I slot print_timing: id  0 | task {task} |        eval time = {gen_ms:.2f} ms / {gen_tokens - 1} tokens (generation)\n"
        f"{rel} I slot      release: id  0 | task {task} | stop processing: n_tokens = {ctx}, truncated = 0\n"
    )
    with contextlib.suppress(OSError):
        with open(LOG_PATH, "a", encoding="utf-8") as handle:
            handle.write(line)


def mark_run_start():
    """Write the run header llama_log.rs keys on."""
    _SPEED["base"] = time.time()
    iso = datetime.now().astimezone().isoformat(timespec="seconds")
    header = (
        f"\n===== {iso}  start: -m {WEIGHTS} -c {SETTINGS['context']} =====\n"
        f"===== engine=facthhorium@{ENGINE} drafter={DRAFTER} · note: {SETTINGS_NOTE} =====\n"
    )
    with contextlib.suppress(OSError):
        with open(LOG_PATH, "a", encoding="utf-8") as handle:
            handle.write(header)


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout=2):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def model_status(path):
    with contextlib.closing(UnixHTTPConnection(path)) as connection:
        connection.request("GET", "/v1/status")
        response = connection.getresponse()
        if response.status != 200:
            return {}
        data = json.load(response)
    return next((entry["loom"] for entry in data["data"] if entry["id"] == MODEL_ID), {})


def warmup(path):
    # The first launch compiles the program for the GPU, which can take several minutes.
    with contextlib.closing(UnixHTTPConnection(path, timeout=900)) as connection:
        payload = {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "What is 17 plus 25? Answer with the number only."}],
            "max_tokens": 96,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"},
        }
        connection.request("POST", "/v1/chat/completions", json.dumps(payload),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        result = json.load(response)
    if response.status != 200 or not result["choices"][0]["message"].get("content"):
        raise RuntimeError(f"Facthhorium warmup failed: {result}")


def log_relay(message):
    with contextlib.suppress(OSError), open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(f"Facthhorium relay: {message}\n")


def log_upstream_error(status, body):
    """Log only recognized categories, never arbitrary upstream text."""
    reason = "unspecified"
    code = "unspecified"
    try:
        payload = json.loads(body)
        error = payload.get("error", payload) if isinstance(payload, dict) else {}
        if isinstance(error, dict):
            candidate = error.get("code") or error.get("type")
            if candidate in ("invalid_request_error", "invalid_request", "server_error", "internal_error", "upstream_error", "context_length_exceeded",
                             "INVALID_ARGUMENT", "OUT_OF_RANGE", "RESOURCE_EXHAUSTED", "INTERNAL", "UNAVAILABLE"):
                code = candidate
            message = error.get("message", "")
            if isinstance(message, str):
                text = message.lower()
                if "image" in text and re.search(r"image (?:count|occurrences)|too many images|at most \d+ images", text):
                    reason = "image count limit"
                elif "context" in text and re.search(r"limit|maximum|max|too long|exceed", text):
                    reason = "context limit"
    except (ValueError, UnicodeError):
        pass
    log_relay(f"upstream chat HTTP {status}; reason={reason}; code={code}")


async def open_upstream(path):
    """Connect to the engine: Loom's unix socket, or Super ROC's loopback port given as tcp:HOST:PORT."""
    if path.startswith("tcp:"):
        host, port = path[4:].rsplit(":", 1)
        return await asyncio.open_connection(host, int(port))
    return await asyncio.open_unix_connection(path)


async def close_writer(writer):
    if writer is not None:
        writer.close()
        with contextlib.suppress(OSError):
            await writer.wait_closed()


REPLY_KEEP_BYTES = 4 * 1024 * 1024


def keep_reply(reply, delta, finish):
    """Accumulate one streamed (or whole, non-streamed) assistant message into `reply`."""
    if finish:
        reply["finish"] = finish
    if not reply["kept"] or not isinstance(delta, dict):
        return
    for key, field in (("content", "content"), ("reasoning_content", "reasoning"), ("reasoning", "reasoning")):
        if isinstance(delta.get(key), str):
            reply[field] += delta[key]
    for i, call in enumerate(delta.get("tool_calls") or []):
        if not isinstance(call, dict):
            continue
        slot = reply["tool_calls"].setdefault(call.get("index", i), {"id": "", "name": "", "arguments": ""})
        slot["id"] = call.get("id") or slot["id"]
        function = call.get("function") or {}
        slot["name"] = function.get("name") or slot["name"]
        if isinstance(function.get("arguments"), str):
            slot["arguments"] += function["arguments"]
    size = len(reply["content"]) + len(reply["reasoning"]) + sum(len(c["arguments"]) for c in reply["tool_calls"].values())
    if size > REPLY_KEEP_BYTES:
        reply["kept"] = False


def _digest(value):
    return hashlib.sha1(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:10]


def _text(content):
    if isinstance(content, str) or content is None:
        return content or ""
    return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in (None, "text"))


def _first_difference(a, b):
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    return f"char {i} of {len(a)}/{len(b)}: streamed {a[max(0, i - 20):i + 20]!r} vs sent {b[max(0, i - 20):i + 20]!r}"


class CacheWatch:
    """Why did a turn re-read? (12-03, V05-BOARD P1 #3)

    Loom reuses a conversation only while the new history extends, token for token, what the engine holds: its
    one idle row, else one of two automatic prefix entries. It never rewinds the row to a divergence, so any
    difference falls back to those entries, which in a long conversation are early or another conversation's:
    a full re-read. For each chat request this logs, when the reused prefix (cached_tokens) falls short of what
    the previous turn left, the likely cause: another conversation used the engine in between, the previous reply
    was cut by max_tokens, or the client's history differs from what was streamed (first differing message or
    field). Logging only: requests and replies pass through unchanged."""

    def __init__(self):
        self.convs = {}
        self.last_key = None

    def request(self, body):
        try:
            payload = json.loads(body)
            messages = payload["messages"]
            assert isinstance(messages, list) and messages
        except (ValueError, KeyError, TypeError, AssertionError, UnicodeError):
            return None
        key = _digest([payload.get("tools"), messages[:2]])
        digests = [_digest(m) for m in messages]
        causes = []
        prev = self.convs.get(key)
        expected = None
        if prev is None:
            causes.append("new conversation")
        else:
            n = len(prev["digests"])
            changed = next((i for i in range(min(n, len(digests))) if digests[i] != prev["digests"][i]), None)
            if changed is not None:
                role = messages[changed].get("role") if isinstance(messages[changed], dict) else "?"
                causes.append(f"client changed message {changed} ({role}) of {n}")
            elif len(messages) <= n:
                causes.append(f"history not extended ({len(messages)} messages, previous request had {n})")
            else:
                expected = prev["held"]
                causes += self.echo_differences(prev["reply"], messages[n])
            if prev["reply"].get("finish") == "length":
                causes.append("previous reply was cut by max_tokens")
            if self.last_key not in (None, key):
                causes.append(f"conversation {self.last_key} used the engine since")
        return {"key": key, "digests": digests, "expected": expected, "causes": causes,
                "held": prev["held"] if prev else None}

    @staticmethod
    def echo_differences(reply, echo):
        """How the client's copy of the previous reply differs from what was streamed."""
        if not reply.get("kept"):
            return []
        if not isinstance(echo, dict) or echo.get("role") != "assistant":
            role = echo.get("role") if isinstance(echo, dict) else type(echo).__name__
            return [f"message after the previous history is {role}, not the assistant reply"]
        out = []
        sent_reasoning = echo.get("reasoning_content") or echo.get("reasoning") or ""
        if not isinstance(sent_reasoning, str):
            sent_reasoning = ""
        if sent_reasoning != reply["reasoning"]:
            out.append("reasoning differs: " + _first_difference(reply["reasoning"], sent_reasoning))
        sent_content = _text(echo.get("content"))
        if sent_content != reply["content"]:
            out.append("content differs: " + _first_difference(reply["content"], sent_content))
        calls = [c for _, c in sorted(reply["tool_calls"].items())]
        sent = echo.get("tool_calls") or []
        if len(sent) != len(calls):
            out.append(f"{len(sent)} tool calls sent back, {len(calls)} streamed")
        for i, (mine, theirs) in enumerate(zip(calls, sent)):
            function = theirs.get("function", {}) if isinstance(theirs, dict) else {}
            if function.get("name") != mine["name"]:
                out.append(f"tool call {i} name {function.get('name')!r} vs streamed {mine['name']!r}")
            args = function.get("arguments")
            try:
                same = (json.loads(args) if isinstance(args, str) else args) == json.loads(mine["arguments"] or "{}")
            except ValueError:
                same = False
            if not same:
                out.append(f"tool call {i} arguments differ")
        return out

    def response(self, ctx, usage, reply):
        if ctx is None or not isinstance(usage, dict):
            return
        prompt = usage.get("prompt_tokens") or 0
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        cached = cached if isinstance(cached, int) else 0
        held = prompt + (usage.get("completion_tokens") or 0)
        key, causes = ctx["key"], ctx["causes"]
        # what this conversation's previous turn left in the engine, as far as this prompt could use it
        left = min(ctx["held"], prompt) if ctx["held"] is not None else None
        short = left is not None and cached < left - 256
        if short or self.last_key not in (None, key):
            log_relay(f"cache: conversation {key} prompt {prompt} reused {cached}"
                      f" (its previous turn left {left if left is not None else 'nothing'})"
                      f"{' SHORT' if short else ''}: {'; '.join(causes) or 'no client-side difference found'}")
        self.convs.pop(key, None)
        self.convs[key] = {"digests": ctx["digests"], "reply": reply, "held": held}
        while len(self.convs) > 8:
            self.convs.pop(next(iter(self.convs)))
        self.last_key = key


CACHE_WATCH = CacheWatch()


class StreamTiming:
    """Observe Loom's unencoded SSE; keeps the reply text (capped) for CacheWatch."""
    def __init__(self):
        self.pending = bytearray()
        self.first = self.last = None
        self.usage = None
        self.done = self.failed = False
        self.skip_line = False
        # the streamed reply, for CacheWatch (capped: a reply past REPLY_KEEP_BYTES is not compared)
        self.reply = {"content": "", "reasoning": "", "tool_calls": {}, "finish": None, "kept": True}

    def feed(self, data, now):
        # Loom emits one data line per event. Long tool arguments still pass
        # through in full. Limit the observer's private copy of any one line.
        parts = data.split(b"\n")
        for i, part in enumerate(parts):
            if len(self.pending) + len(part) > 1024 * 1024:
                self.skip_line = True
                self.pending.clear()
            if not self.skip_line:
                self.pending.extend(part)
            if i == len(parts) - 1:
                break
            if not self.skip_line and self.pending.startswith(b"data:"):
                payload = self.pending[5:].strip()
                if payload == b"[DONE]":
                    self.done = True
                else:
                    try:
                        event = json.loads(payload)
                    except (ValueError, UnicodeError):
                        event = None
                    if isinstance(event, dict):
                        self.failed |= "error" in event
                        if event.get("usage"):
                            self.usage = event["usage"]
                        for choice in event.get("choices", []):
                            delta = choice.get("delta") or {}
                            if any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls")):
                                if self.first is None:
                                    self.first = now
                                self.last = now
                            keep_reply(self.reply, delta, choice.get("finish_reason"))
            self.pending.clear()
            self.skip_line = False

    def record(self, started):
        if self.done and not self.failed and self.usage and self.first and self.last > self.first:
            prompt = self.usage.get("prompt_tokens", 0)
            generated = self.usage.get("completion_tokens", 0)
            details = self.usage.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else 0
            if not isinstance(cached, int):
                cached = 0
            if prompt > 0 and generated > 1:
                record_speed(prompt, generated, started, self.first, self.last, cached)


class SSEFrames:
    """Publish complete events so an upstream failure cannot tear a JSON delta."""
    separator = re.compile(rb"\r?\n\r?\n")

    def __init__(self):
        self.pending = tempfile.SpooledTemporaryFile(max_size=1024 * 1024)
        self.tail = b""

    async def forward(self, data, writer, timing):
        prefix = len(self.tail)
        scan = self.tail + data if prefix else data
        start = 0
        for match in self.separator.finditer(scan):
            end = match.end() - prefix
            if end <= 0:
                continue
            piece = data[start:end]
            now = time.monotonic()
            if self.pending.tell():
                self.pending.write(piece)
                self.pending.seek(0)
                while part := self.pending.read(65536):
                    timing.feed(part, now)
                    writer.write(part)
                    await writer.drain()
                self.pending.seek(0)
                self.pending.truncate()
            else:
                timing.feed(piece, now)
                writer.write(piece)
            start = end
        if start < len(data):
            self.pending.write(data[start:])
            self.tail = scan[-3:] if not start else data[start:][-3:]
        else:
            self.tail = b""
        await writer.drain()


# Loom reserves a request's whole max_tokens before it starts and refuses the request when input plus
# max_tokens exceeds the context. Clients such as Pi send a large fixed max_tokens with every request
# (65,536), so a conversation would be refused long before it fills the context. On that refusal the relay
# retries once with max_tokens cut to the room that is left, when that room is at least MIN_FITTED_REPLY
# tokens (or the whole request). Otherwise the refusal goes through, so the client compacts its history.
CONTEXT_REFUSAL = re.compile(rb"available context size of (\d+) tokens: (\d+) input tokens and max_tokens=(\d+)")
MIN_FITTED_REPLY = 8192

# Under the shared memory budget (--memory_bytes), a long conversation can also be refused with HTTP 503
# RESOURCE_EXHAUSTED "retained state leaves insufficient completion capacity": the prompt fits, but its pages
# plus the reserved max_tokens and the retained prefix state do not. Pi's max_tokens is the whole context
# left (about 77,000 tokens, 1.3 GB of Q8 KV, at 181,000 input tokens), so the relay retries with
# max_tokens capped at 32,768 and then 8,192. If that still does not fit, the client gets the context
# refusal llama.cpp sends (status 400, "exceeds the available context size"), which Pi answers by compacting.
CAPACITY_REFUSAL = re.compile(rb"insufficient completion capacity")
CAPACITY_CAPS = (32768, 8192)


class BufferedReader:
    """Replays the part of a response body the relay already read, then reads on from upstream."""

    def __init__(self, data, reader):
        self.data, self.reader = bytes(data), reader

    async def read(self, size):
        if not self.data:
            return await self.reader.read(size)
        piece, self.data = self.data[:size], self.data[size:]
        return piece


async def read_error_body(reader, response):
    fields = {key.lower(): value.strip() for line in response.split(b"\r\n")[1:]
              if b":" in line for key, value in [line.split(b":", 1)]}
    length = fields.get(b"content-length", b"")
    if length.isdigit():
        return await reader.readexactly(min(int(length), 65536))
    data = bytearray()
    while len(data) <= 65536 and (piece := await reader.read(65536)):
        data.extend(piece)
    return bytes(data)


def fitted_request(header, body, error):
    """The request with max_tokens cut to the remaining context, or None to pass the refusal through."""
    match = CONTEXT_REFUSAL.search(error)
    if not match:
        return None
    context, inputs, asked = map(int, match.groups())
    room = context - inputs
    if room >= asked or room < min(asked, MIN_FITTED_REPLY):
        return None
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    payload["max_tokens"] = room
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = room
    body = json.dumps(payload, ensure_ascii=False).encode()
    lines = [line for line in header.split(b"\r\n") if line and not line.lower().startswith(b"content-length:")]
    header = b"\r\n".join(lines + [b"Content-Length: " + str(len(body)).encode()]) + b"\r\n\r\n"
    log_relay(f"max_tokens {asked} -> {room}: {inputs} input tokens in a {context}-token context")
    return header, body


def capped_request(header, body, cap):
    """The request with max_tokens (and max_completion_tokens) lowered to `cap`, or None if it asks for no more."""
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    asked = [payload.get(key) for key in ("max_tokens", "max_completion_tokens")]
    asked = [value for value in asked if isinstance(value, int) and not isinstance(value, bool)]
    if not asked or max(asked) <= cap:
        return None
    for key in ("max_tokens", "max_completion_tokens"):
        if key in payload:
            payload[key] = min(payload[key], cap) if isinstance(payload[key], int) else cap
    body = json.dumps(payload, ensure_ascii=False).encode()
    lines = [line for line in header.split(b"\r\n") if line and not line.lower().startswith(b"content-length:")]
    header = b"\r\n".join(lines + [b"Content-Length: " + str(len(body)).encode()]) + b"\r\n\r\n"
    log_relay(f"max_tokens {max(asked)} -> {cap}: memory budget refusal")
    return header, body


LOOM_OVERFLOW = ("the conversation and its reply do not fit the engine's memory budget "
                 "(Loom: retained state leaves insufficient completion capacity)")
# Super ROC refuses a prompt that fills its context with HTTP 400, code context_length_exceeded ("prompt has N
# tokens but the context is C"), words that Pi's overflow patterns do not all catch; the relay sends it on in
# llama.cpp's words. Super ROC caps max_tokens to the room left by itself, so there is no reply-size retry.
ENGINE_OVERFLOW = re.compile(rb'"context_length_exceeded"')


def engine_overflow_detail(error):
    with contextlib.suppress(ValueError, UnicodeError, AttributeError, TypeError):
        return "Super ROC: " + json.loads(error)["error"]["message"]
    return "Super ROC: the prompt fills the context"


def overflow_response(detail=LOOM_OVERFLOW):
    """A context refusal in llama.cpp's words, which clients such as Pi answer by compacting the history."""
    body = json.dumps({"error": {
        "code": 400, "type": "exceed_context_size_error",
        "message": f"the request exceeds the available context size: {detail}"}}).encode()
    return (b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: "
            + str(len(body)).encode() + b"\r\n\r\n"), body


class ClosedReader:
    async def read(self, size):
        return b""


# rati0's model_yield frees the memory for a build by saving the conversation with llama.cpp's slot API
# (POST /slots/N?action=save, a file of the KV cache), unloading the server and restoring the file into
# the next process. Loom has no slot files: it keeps the history in the process, and with elastic backing
# it can return the weights while keeping that history (docs: serving/workflows/operate-model-server.md,
# "Control weight residency independently"). So for a caller that asks with "in_place": true:
#   save    records the conversation this process holds; no file is written; the answer says in_place;
#   park    closes admission (drain), returns the weights, the image projector and idle workspace;
#           the KV and prefix history stay (about 16 GiB freed on XS);
#   restore reloads the weights, reopens admission and answers n_restored only for a save this same
#           process answered (a restarted engine says 404, so the caller knows the conversation is gone).
# A chat request that arrives while parked reopens admission first (the weights then load on demand), so a
# caller that never restores cannot leave the engine closed. Without "in_place" the save is refused as
# before, so callers that need a file they can restore after an unload (pause, h0t) see no change.
SLOT_ROUTE = re.compile(rb"^/slots/(\d+)\?action=([a-z]+)$")
SLOT_WAIT_SECONDS = 120
_SLOTS = {"context": 0, "saved": {}, "parked": False, "lock": None}


def slot_lock():
    if _SLOTS["lock"] is None:
        _SLOTS["lock"] = asyncio.Lock()
    return _SLOTS["lock"]


def loom_call(path, method, route, payload=None, timeout=30):
    """One request to Loom's control API; (status, JSON body or {})."""
    with contextlib.closing(UnixHTTPConnection(path, timeout=timeout)) as connection:
        if payload is None:
            connection.request(method, route)
        else:
            connection.request(method, route, json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        raw = response.read()
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        data = {}
    return response.status, data if isinstance(data, dict) else {}


def pool_memory(path):
    """The pool's retained accounting from /v1/status (committed, releasing bytes)."""
    _, data = loom_call(path, "GET", "/v1/status")
    pools = data.get("server", {}).get("resources", {}).get("pools", [])
    return pools[0].get("memory", {}).get("retained", {}) if pools else {}


def wait_loom(path, done, what):
    """Poll our model's status until done(status) holds; raise with `what` when it does not."""
    until = time.monotonic() + SLOT_WAIT_SECONDS
    while time.monotonic() < until:
        status = model_status(path)
        if status.get("error"):
            raise RuntimeError(f"{what}: Loom reports {status['error']}")
        if done(status):
            return status
        time.sleep(0.2)
    raise RuntimeError(f"{what}: not done after {SLOT_WAIT_SECONDS} s")


def loom_control(path, route, payload, what):
    """A residency or admission call, retried while Loom answers 409 (another operation pending)."""
    until = time.monotonic() + SLOT_WAIT_SECONDS
    while True:
        status, data = loom_call(path, "POST", route, payload)
        if status in (200, 202):
            return data
        if status != 409 or time.monotonic() > until:
            raise RuntimeError(f"{what}: Loom answered {status} {json.dumps(data)[:200]}")
        time.sleep(0.2)


def park_model(path):
    """Drain, return weights and idle workspace; the history stays. Bytes released, bytes still held."""
    before = pool_memory(path).get("committed_bytes", 0)
    model = {"model": MODEL_ID}
    loom_control(path, "/v1/models/drain", model, "drain")
    _SLOTS["parked"] = True
    wait_loom(path, lambda s: s.get("status", {}).get("admission") == "drained", "drain")
    idle = lambda s: s.get("parameter_operation") == "idle"
    status = model_status(path)
    if status.get("parameters", {}).get("primary", {}).get("active"):
        loom_control(path, "/v1/models/deactivate", model, "deactivate weights")
        wait_loom(path, lambda s: idle(s) and not s.get("parameters", {}).get("primary", {}).get("active"),
                  "deactivate weights")
        status = model_status(path)
    if status.get("parameters", {}).get("image", {}).get("active"):
        loom_control(path, "/v1/models/deactivate", {**model, "component": "image"}, "deactivate projector")
        wait_loom(path, lambda s: idle(s) and not s.get("parameters", {}).get("image", {}).get("active"),
                  "deactivate projector")
    loom_call(path, "POST", "/v1/pools/trim", {"pool": status.get("pool", "pool"), "target_bytes": 0})
    until = time.monotonic() + SLOT_WAIT_SECONDS
    while (memory := pool_memory(path)).get("releasing_bytes", 0) and time.monotonic() < until:
        time.sleep(0.2)
    after = memory.get("committed_bytes", 0)
    return max(0, before - after), after


def unpark_model(path, activate):
    """Reopen admission; with activate, load the weights first so the next reply does not wait for them."""
    model = {"model": MODEL_ID}
    if activate:
        loom_control(path, "/v1/models/activate", model, "activate weights")
        wait_loom(path, lambda s: s.get("parameter_operation") == "idle"
                  and s.get("parameters", {}).get("primary", {}).get("active"), "activate weights")
    loom_control(path, "/v1/models/undrain", model, "undrain")
    _SLOTS["parked"] = False


def json_response(status, reason, payload):
    body = json.dumps(payload).encode()
    return (f"HTTP/1.1 {status} {reason}\r\nConnection: close\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n").encode() + body


def slot_error(status, reason, kind, message):
    return json_response(status, reason, {"error": {"code": status, "type": kind, "message": message}})


def completion_context(answer):
    """The tokens the engine holds after a /completion answer (plain JSON, or SSE whose last event is the final
    object): prompt plus generated. Ignored when the answer carries no counts."""
    text = answer.decode("utf-8", "replace").strip()
    if text.startswith("data:"):
        events = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
        text = next((e for e in reversed(events) if e.startswith("{")), "")
    with contextlib.suppress(ValueError, AttributeError, TypeError):
        final = json.loads(text)
        evaluated, predicted = final.get("tokens_evaluated"), final.get("tokens_predicted")
        if isinstance(evaluated, int) and evaluated > 0:
            _SLOTS["context"] = evaluated + (predicted if isinstance(predicted, int) else 0)


# Qwen4 (Super ROC) since v0.7.1: Super ROC writes no slot files, but its disk tier (superroc.py, "--cache-disk")
# checkpoints every prompt's end and survives an unload or a restart, and a request restores the longest stored
# prefix of its prompt by itself (2.4 s instead of 54 s for 94,633 tokens after a restart, 2026-12-16). So rati0's
# slot calls (h0t, pause, model_yield) are answered with a marker file in rati0's slot folder:
#   save     waits until the disk tier has finished writing, then writes <filename> as a small JSON file (format
#            MARKER_FORMAT, the token count) and answers n_saved like llama-server; never in place, so a yield
#            unloads the model instead of parking it;
#   restore  reads that file back and answers n_restored; nothing is loaded now: the next request finds the
#            checkpoint on disk (or in RAM) by its prompt. A llama-server slot file is refused (400).
# A restored conversation reads again at most 2,048 tokens plus its own turn (the disk tier keeps checkpoints at
# least 2,048 tokens apart). An entry the disk LRU (12 GiB) evicted since is read again in full, as before.
# With FACTHHORIUM_CACHE_DISK=off every action is refused as before (501).
MARKER_FORMAT = "g0lden-superroc-disk-checkpoint"
SLOT_DIR = Path(os.environ.get("RATIO_SLOT_DIR") or "~/.local/share/ai-workspace/slots").expanduser()
DISK_TIER = superroc.cache_disk(os.environ)[0] if QWEN4 else None
DISK_QUIET_SECONDS = 2.0
DISK_WAIT_SECONDS = 180


def disk_tier_busy():
    """(files being written, entries) of the disk tier: a capture is still landing while the first is non-zero."""
    root = DISK_TIER[0] / "v2"
    def count(sub):
        with contextlib.suppress(OSError):
            return sum(1 for _ in os.scandir(root / sub))
        return 0
    return count("tmp"), count("manifests") + count("private")


async def wait_disk_quiet():
    """Until no file is being written and the entry count held for DISK_QUIET_SECONDS; False after the cap."""
    deadline = time.monotonic() + DISK_WAIT_SECONDS
    last, since = None, time.monotonic()
    while time.monotonic() < deadline:
        busy, entries = await asyncio.to_thread(disk_tier_busy)
        state = (busy, entries)
        if state != last:
            last, since = state, time.monotonic()
        elif busy == 0 and time.monotonic() - since >= DISK_QUIET_SECONDS:
            return True
        await asyncio.sleep(0.25)
    return False


def slot_path(filename):
    """The slot file for a client name, or None for a name that is not a plain file name."""
    if not isinstance(filename, str) or not filename or "/" in filename or filename in (".", "..") \
            or "\0" in filename:
        return None
    return SLOT_DIR / filename


async def superroc_slot_action(slot, action, request):
    if DISK_TIER is None:
        return slot_error(501, "Not Implemented", "not_supported_error",
                          "the Qwen4 backend keeps conversations only with its disk tier, which is off "
                          "(FACTHHORIUM_CACHE_DISK); unload the model instead")
    if action not in ("save", "restore"):
        return slot_error(501, "Not Implemented", "not_supported_error",
                          f"slot action {action!r} is not supported by the Qwen4 backend (save and restore are)")
    path = slot_path(request.get("filename"))
    if path is None:
        return slot_error(400, "Bad Request", "invalid_request_error", "filename must be a plain file name")
    started = time.monotonic()
    elapsed = lambda: round((time.monotonic() - started) * 1000, 1)
    async with slot_lock():
        if action == "save":
            if not await wait_disk_quiet():
                log_relay(f"slot {slot} save {path.name}: the disk tier was still writing after "
                          f"{DISK_WAIT_SECONDS} s; saved anyway")
            tokens = _SLOTS["context"]
            marker = {"format": MARKER_FORMAT, "version": 1, "model": MODEL_ID, "tokens": tokens,
                      "saved": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            data = (json.dumps(marker) + "\n").encode()
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_name(f".{path.name}.tmp")
                temp.write_bytes(data)
                os.replace(temp, path)
            except OSError as exc:
                return slot_error(500, "Internal Server Error", "server_error", f"save failed: {exc}")
            log_relay(f"slot {slot} save: {path.name}, {tokens} tokens kept by the disk tier, {elapsed() / 1000:.1f} s")
            return json_response(200, "OK", {"id_slot": slot, "filename": path.name, "n_saved": tokens,
                                             "n_written": len(data), "in_place": False, "kept": "disk-tier",
                                             "timings": {"save_ms": elapsed()}})
        try:
            marker = json.loads(path.read_bytes())
        except FileNotFoundError:
            return slot_error(404, "Not Found", "not_found_error", f"no slot file {path.name}")
        except (OSError, ValueError, UnicodeError):
            marker = None
        if not isinstance(marker, dict) or marker.get("format") != MARKER_FORMAT \
                or not isinstance(marker.get("tokens"), int):
            return slot_error(400, "Bad Request", "invalid_request_error",
                              f"{path.name} is not a g0lden Qwen4 checkpoint (another engine wrote it)")
        tokens = marker["tokens"]
        log_relay(f"slot {slot} restore: {path.name}, {tokens} tokens; the next request reads them from the "
                  f"disk tier")
        return json_response(200, "OK", {"id_slot": slot, "filename": path.name, "n_restored": tokens,
                                         "n_read": 0, "in_place": False, "kept": "disk-tier",
                                         "timings": {"restore_ms": elapsed()}})


async def slot_action(path, slot, action, body):
    """llama.cpp's slot actions, answered in place (see above)."""
    try:
        request = json.loads(body) if body else {}
    except ValueError:
        request = None
    if not isinstance(request, dict):
        return slot_error(400, "Bad Request", "invalid_request_error", "the body must be a JSON object")
    if QWEN4:
        return await superroc_slot_action(slot, action, request)
    filename = request.get("filename")
    started = time.monotonic()
    elapsed = lambda: round((time.monotonic() - started) * 1000, 1)
    async with slot_lock():
        try:
            if action == "save":
                if request.get("in_place") is not True or not isinstance(filename, str):
                    return slot_error(501, "Not Implemented", "not_supported_error",
                                      "Facthhorium keeps the conversation inside the engine process and writes no "
                                      "slot files; send {\"filename\": ..., \"in_place\": true} to keep it in place")
                tokens = _SLOTS["context"]
                _SLOTS["saved"][filename] = tokens
                log_relay(f"slot {slot} save in place: {filename}, {tokens} tokens")
                return json_response(200, "OK", {"id_slot": slot, "filename": filename, "n_saved": tokens,
                                                 "n_written": 0, "in_place": True, "timings": {"save_ms": elapsed()}})
            if action == "park":
                released, held = await asyncio.to_thread(park_model, path)
                log_relay(f"slot {slot} park: released {released / 2**30:.2f} GiB, {held / 2**30:.2f} GiB still "
                          f"held, {elapsed() / 1000:.1f} s")
                return json_response(200, "OK", {"id_slot": slot, "parked": True, "released_bytes": released,
                                                 "committed_bytes": held, "timings": {"park_ms": elapsed()}})
            if action == "restore":
                if _SLOTS["parked"]:
                    await asyncio.to_thread(unpark_model, path, True)
                if not isinstance(filename, str) or filename not in _SLOTS["saved"]:
                    return slot_error(404, "Not Found", "not_found_error",
                                      "this engine process holds no saved conversation by that name "
                                      "(it was restarted, or never saved it)")
                tokens = _SLOTS["saved"].pop(filename)
                log_relay(f"slot {slot} restore in place: {filename}, {tokens} tokens, {elapsed() / 1000:.1f} s")
                return json_response(200, "OK", {"id_slot": slot, "filename": filename, "n_restored": tokens,
                                                 "n_read": 0, "in_place": True, "timings": {"restore_ms": elapsed()}})
        except (OSError, RuntimeError, http.client.HTTPException) as exc:
            log_relay(f"slot {slot} {action} failed: {exc}")
            return slot_error(500, "Internal Server Error", "server_error", f"{action} failed: {exc}")
    return slot_error(501, "Not Implemented", "not_supported_error", f"slot action {action!r} is not supported")


async def reopen_if_parked(path):
    """A chat request while parked: reopen admission; the weights load on demand."""
    if not _SLOTS["parked"]:
        return
    async with slot_lock():
        if _SLOTS["parked"]:
            log_relay("chat request while parked: reopening admission")
            try:
                await asyncio.to_thread(unpark_model, path, False)
            except (OSError, RuntimeError, http.client.HTTPException) as exc:
                log_relay(f"reopening admission failed: {exc}")


async def relay(path, client_reader, client_writer):
    upstream = None
    wrote_response = False
    started = time.monotonic()
    timing = frames = None
    error_status = None
    error_body = bytearray()
    side = "client request"
    try:
        header = await client_reader.readuntil(b"\r\n\r\n")
        lines = [line for line in header.split(b"\r\n")
                 if line.lower().rstrip(b" \t") != b"accept-encoding:"]
        header = b"\r\n".join(lines)
        fields = {key.lower(): value.strip() for line in lines[1:] if b":" in line
                  for key, value in [line.split(b":", 1)]}
        is_chat = lines[0].split(b" ")[:2] == [b"POST", b"/v1/chat/completions"]
        # llama-server's raw /completion (rati0's h0t prefill and slot rewind): its answer's token counts are
        # what the engine holds afterwards, which a Qwen4 slot save reports
        is_completion = lines[0].split(b" ")[:2] == [b"POST", b"/completion"]
        if QWEN4 and lines[0].endswith(b" HTTP/1.1"):
            # Super ROC streams HTTP/1.1 responses chunked; asked in HTTP/1.0 it sends the close-delimited SSE
            # that the timing, keepalive and framing code below reads (Loom's framing).
            lines[0] = lines[0][:-len(b"HTTP/1.1")] + b"HTTP/1.0"
            header = b"\r\n".join(lines)
        if b"transfer-encoding" in fields:
            # Preserve the original streaming upload path; no replay.
            side = "upstream connection"
            reader, upstream = await open_upstream(path)
            upstream.write(header)
            async def upload():
                while piece := await client_reader.read(65536):
                    upstream.write(piece)
                    await upstream.drain()
                if upstream.can_write_eof():
                    upstream.write_eof()
            task = asyncio.create_task(upload())
            try:
                while piece := await reader.read(65536):
                    client_writer.write(piece)
                    await client_writer.drain()
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            return
        size = int(fields.get(b"content-length", b"0"))
        if size < 0 or size > REQUEST_BODY_BYTES:
            client_writer.write(b"HTTP/1.1 413 Payload Too Large\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
            await client_writer.drain()
            return
        body = await client_reader.readexactly(size)
        target = lines[0].split(b" ")
        slot = SLOT_ROUTE.match(target[1]) if len(target) > 2 and target[0] == b"POST" else None
        if slot:
            side = "downstream write"
            client_writer.write(await slot_action(path, int(slot.group(1)), slot.group(2).decode(), body))
            await client_writer.drain()
            return
        watch = await asyncio.to_thread(CACHE_WATCH.request, body) if is_chat and body else None
        if is_chat:
            side = "upstream request"
            await reopen_if_parked(path)
        attempts = 3 if is_chat and body else 1
        for attempt in range(1, attempts + 1):
            try:
                side = "upstream request"
                reader, upstream = await open_upstream(path)
                upstream.writelines((header, body))
                await upstream.drain()
                response = await reader.readuntil(b"\r\n\r\n")
                break
            except (OSError, asyncio.IncompleteReadError) as exc:
                await close_writer(upstream)
                upstream = None
                if attempt == attempts:
                    raise
                log_relay(f"retry {attempt}/{attempts-1} before headers ({type(exc).__name__})")
                await asyncio.sleep(0.1)
        if is_chat and response.split(b" ", 2)[1:2] == [b"400"]:
            side = "upstream read"
            error = await read_error_body(reader, response)
            fitted = fitted_request(header, body, error)
            if fitted is None and ENGINE_OVERFLOW.search(error):
                log_relay(f"context refusal sent in llama.cpp's words ({engine_overflow_detail(error)})")
                await close_writer(upstream)
                upstream = None
                response, error = overflow_response(engine_overflow_detail(error))
                reader = BufferedReader(error, ClosedReader())
            elif fitted is None:
                reader = BufferedReader(error, reader)
            else:
                await close_writer(upstream)
                upstream = None
                side = "upstream request"
                reader, upstream = await open_upstream(path)
                upstream.writelines(fitted)
                await upstream.drain()
                response = await reader.readuntil(b"\r\n\r\n")
        if is_chat and response.split(b" ", 2)[1:2] == [b"503"]:
            side = "upstream read"
            error = await read_error_body(reader, response)
            caps = list(CAPACITY_CAPS)
            while CAPACITY_REFUSAL.search(error):
                capped = None
                while caps and capped is None:
                    capped = capped_request(header, body, caps.pop(0))
                if capped is None:
                    log_relay("memory budget refusal after max_tokens retries: sent as a context refusal")
                    await close_writer(upstream)
                    upstream = None
                    response, error = overflow_response()
                    reader = ClosedReader()
                    break
                header, body = capped
                await close_writer(upstream)
                upstream = None
                side = "upstream request"
                reader, upstream = await open_upstream(path)
                upstream.writelines(capped)
                await upstream.drain()
                response = await reader.readuntil(b"\r\n\r\n")
                if response.split(b" ", 2)[1:2] != [b"503"]:
                    error = b""
                    break
                side = "upstream read"
                error = await read_error_body(reader, response)
            reader = BufferedReader(error, reader)
        side = "downstream write"
        wrote_response = True
        client_writer.write(response)
        await client_writer.drain()
        resp_fields = {key.lower(): value.strip().lower() for line in response.split(b"\r\n")[1:]
                       if b":" in line for key, value in [line.split(b":", 1)]}
        status_parts = response.split(b"\r\n", 1)[0].split()
        if is_chat and len(status_parts) > 1 and status_parts[1].isdigit():
            status = int(status_parts[1])
            if 400 <= status <= 599:
                error_status = status
        # Loom uses close-delimited, uncompressed SSE. Only that framing
        # permits insertion of SSE comment events without HTTP re-encoding.
        if (is_chat and resp_fields.get(b"content-type", b"").split(b";")[0] == b"text/event-stream"
                and not {b"content-length", b"transfer-encoding", b"content-encoding"} & resp_fields.keys()):
            timing = StreamTiming()
            frames = SSEFrames()
        # a whole (non-streamed) chat answer: its usage is what a slot save in place reports
        plain = bytearray() if is_chat and timing is None and error_status is None else None
        raw_answer = bytearray() if is_completion else None
        while True:
            side = "upstream read"
            if timing is None:
                piece = await reader.read(65536)
            else:
                try:
                    piece = await asyncio.wait_for(reader.read(65536), SSE_KEEPALIVE_SECONDS)
                except TimeoutError:
                    if not timing.done:
                        side = "downstream keepalive"
                        client_writer.write(b": keepalive\n\n")
                        await client_writer.drain()
                    continue
            if not piece:
                if timing is not None and not timing.done:
                    raise EOFError("stream ended before [DONE]")
                break
            if error_status is not None and len(error_body) <= 65536:
                error_body.extend(piece[:65537 - len(error_body)])
            if plain is not None:
                plain = plain + piece if len(plain) + len(piece) <= 4 * 1024 * 1024 else None
            if raw_answer is not None:
                raw_answer = raw_answer + piece if len(raw_answer) + len(piece) <= 4 * 1024 * 1024 else None
            side = "downstream write"
            if frames is not None:
                await frames.forward(piece, client_writer, timing)
            else:
                client_writer.write(piece)
                await client_writer.drain()
        if plain is not None:
            with contextlib.suppress(ValueError, UnicodeError, AttributeError):
                answer = json.loads(plain)
                usage = answer.get("usage") or {}
                if usage.get("prompt_tokens"):
                    _SLOTS["context"] = usage["prompt_tokens"] + usage.get("completion_tokens", 0)
                    reply = {"content": "", "reasoning": "", "tool_calls": {}, "finish": None, "kept": True}
                    choice = (answer.get("choices") or [{}])[0]
                    keep_reply(reply, choice.get("message") or {}, choice.get("finish_reason"))
                    CACHE_WATCH.response(watch, usage, reply)
        if raw_answer:
            completion_context(bytes(raw_answer))
        if timing is not None:
            timing.record(started)
            if timing.done and not timing.failed and timing.usage:
                # what the engine holds after this reply: what a slot save in place reports
                _SLOTS["context"] = timing.usage.get("prompt_tokens", 0) + timing.usage.get("completion_tokens", 0)
                CACHE_WATCH.response(watch, timing.usage, timing.reply)
    except (OSError, EOFError, ValueError, asyncio.LimitOverrunError) as exc:
        log_relay(f"{side}: {type(exc).__name__} ({exc}); response_started={wrote_response}")
        with contextlib.suppress(OSError):
            if side.startswith("upstream") and not wrote_response:
                body = b'{"error":{"message":"Facthhorium upstream connection failed","type":"upstream_error"}}'
                client_writer.write(b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
            elif side == "upstream read" and timing and not timing.done:
                client_writer.write(b'data: {"error":{"message":"Facthhorium stream ended before completion","type":"upstream_error"}}\n\ndata: [DONE]\n\n')
            await client_writer.drain()
    finally:
        if error_status is not None:
            log_upstream_error(error_status, error_body if len(error_body) <= 65536 else b"")
        if frames is not None:
            frames.pending.close()
        await close_writer(upstream)
        await close_writer(client_writer)


def exec_loom(path):
    # IREE falls back to POSIX I/O when io_uring is unavailable. Scope this to
    # the Loom child so buffered reads work under the user manager's memlock limit.
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = (ctypes.c_uint32,)
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    seccomp.seccomp_rule_add.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint)
    seccomp.seccomp_load.argtypes = (ctypes.c_void_p,)
    seccomp.seccomp_release.argtypes = (ctypes.c_void_p,)
    seccomp.seccomp_release.restype = None
    allow = 0x7FFF0000  # SCMP_ACT_ALLOW
    return_enosys = 0x00050000 | errno.ENOSYS  # SCMP_ACT_ERRNO(ENOSYS)
    context = seccomp.seccomp_init(allow)
    if not context:
        raise RuntimeError("Unable to initialize Loom's syscall filter")
    try:
        result = seccomp.seccomp_rule_add(
            context, return_enosys, seccomp.seccomp_syscall_resolve_name(b"io_uring_setup"), 0
        )
        if result == 0:
            result = seccomp.seccomp_load(context)
        if result != 0:
            raise OSError(-result, os.strerror(-result))
    finally:
        seccomp.seccomp_release(context)
    loom = shutil.which("loom-serve")
    if not loom:
        raise RuntimeError("loom-serve was not found on PATH; install hrx-loom first")
    light = os.environ.get("RATI0_LOOM_LIGHT") == "1"
    device = "amdgpu" if light else "amdgpu://?completion_spin_ns=4294967295"
    # Loom grows to this budget whatever the context length (12-03: ~25.3 GiB of 26 at 48K and at 99K), so on a
    # 32 GB machine it decides how much is left for the desktop. FACTHHORIUM_MEMORY sets it, e.g. 24gib.
    memory = os.environ.get("FACTHHORIUM_MEMORY", "26gib")
    if not re.fullmatch(r"[1-9]\d*(?:gib|mib)", memory):
        raise RuntimeError(f"FACTHHORIUM_MEMORY must look like 24gib or 24576mib, not {memory!r}")
    resource_options = [
        "--wait_mode=blocking",
        "--workers=4",
        "--workspace_idle_ms=8000",
        "--parameter_idle_ms=60000",
        "--memory_bytes=" + memory,
    ] if light else []
    # The deployment document sits next to the socket, in the run's temporary directory.
    document = Path(path).with_name("deployment.json")
    document.write_text(json.dumps(deployment(SETTINGS), indent=2), encoding="utf-8")
    os.execv(loom, [
        loom,
        "--model=" + str(document),
        "--device=" + device,
        "--listen=unix:" + path,
        f"--request_body_bytes={REQUEST_BODY_BYTES}",
        "--parameter_mode=file",
        "--weight_slab_bytes=64mib",
        "--state_slab_bytes=8mib",
        *resource_options,
    ])


async def serve(port, path):
    # Capture loom-serve's stderr. It is exec'd (os.execv) so this file receives
    # the runtime's fatal messages (capacity, context, "terminated", panics)
    # that were previously discarded, leaving only llama-swap's opaque
    # "upstream disconnection during streaming" with no cause.
    loom_log = open(LOOM_LOG_PATH, "a", encoding="utf-8")
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable, __file__, "--exec-loom", path, stderr=loom_log
        )
    finally:
        loom_log.close()
    exited = asyncio.create_task(process.wait())
    try:
        while not exited.done():
            try:
                status = await asyncio.to_thread(model_status, path)
            except (OSError, http.client.HTTPException):
                status = {}
            if status.get("registration") == "failed":
                raise RuntimeError(f"Facthhorium model preparation failed: {status.get('error', 'unknown error')}")
            if status.get("registration") == "ready":
                break
            await asyncio.sleep(0.25)
        if exited.done():
            raise RuntimeError(f"Facthhorium (Loom) exited during startup with status {exited.result()}")
        await asyncio.to_thread(warmup, path)
        await asyncio.to_thread(mark_run_start)
        server = await asyncio.start_server(lambda r, w: relay(path, r, w), "127.0.0.1", port)
        async with server:
            code = await asyncio.shield(exited)
        if code:
            raise RuntimeError(f"Facthhorium (Loom) exited with status {code}")
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(asyncio.shield(exited), 5)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await exited


async def serve_superroc(port):
    """Qwen4: start Super ROC in its container, then relay to its loopback port."""
    process = None
    try:
        process, engine_port = await superroc.start(SETTINGS, MODEL_ID, SUPERROC_LOG_PATH, os.environ)
        await asyncio.to_thread(mark_run_start)
        path = f"tcp:127.0.0.1:{engine_port}"
        server = await asyncio.start_server(lambda r, w: relay(path, r, w), "127.0.0.1", port)
        async with server:
            code = await asyncio.shield(asyncio.ensure_future(process.wait()))
        if code:
            raise RuntimeError(f"g0lden (Super ROC) exited with status {code}; see {SUPERROC_LOG_PATH}")
    finally:
        if process is not None:
            await superroc.stop(process, os.environ)
        else:
            await asyncio.to_thread(superroc.remove_container, os.environ)


async def main(port):
    with tempfile.TemporaryDirectory(prefix="rati0-loom-") as directory:
        engine = serve_superroc(port) if QWEN4 else serve(port, str(Path(directory) / "api.sock"))
        task = asyncio.create_task(engine)
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
        with contextlib.suppress(asyncio.CancelledError):
            await task


if __name__ == "__main__":
    if sys.argv[1] == "--exec-loom":
        exec_loom(sys.argv[2])
    else:
        print(f"facthhorium: {MODEL_ID}, {SETTINGS_NOTE}, context {SETTINGS['context']}, "
              f"draft depth {SETTINGS['draft_depth']}",
              file=sys.stderr, flush=True)
        if LORA:
            prepare_lora(CARD, LORA)
        if SETTINGS["context"] > SETTINGS["tested_context"]:
            print(f"facthhorium: context {SETTINGS['context']} is above {SETTINGS['tested_context']}, the largest "
                  f"tested for {SETTINGS['preset']} on a 32 GB machine; long requests can run out of GPU memory",
                  file=sys.stderr, flush=True)
        asyncio.run(main(int(sys.argv[1])))

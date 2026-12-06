"""Qwen4-35B-A3B on Super ROC: Facthhorium's second backend (FACTHHORIUM_MODEL=qwen4).

Inkling 2 Mini runs on Loom with the programs in program/. Qwen4 runs on a patched Super ROC
(superroc/: the patch, the container files and the build script) in a ROCm 7.2 container. server.py's relay
sits in front of both engines, so clients get the same speed log, context refusals and slot answers.
"""
import asyncio
import contextlib
import ctypes
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODEL_ID = "qwen4-35b-a3b"
# Unsloth's UD-IQ4_XS: shard 1 is the model (with its own MTP block, unused: the ggml-org head drafts better),
# shard 2 the per-layer n-gram table. Super ROC reads the BF16 projector only.
FILES = {
    "model": "parameter/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "table": "parameter/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    "mtp": "parameter/mtp-Qwen4-35B-A3B-Q8_0.gguf",
    "mmproj": "parameter/mmproj-Qwen4-35B-A3B-BF16.gguf",
}
MAX_CONTEXT = 262144  # the model's own window
# The largest context tested on a 32 GB Radeon 8060S machine per KV format (with vision and MTP depth 2):
# Q8 at 225,280 left 2.0-2.2 GB of system memory free (2026-12-06); FP16 was tested to 65,536.
TESTED_CONTEXT = {"q8": 225280, "f16": 65536}
PREFILL_CHUNKS = (512, 1024, 2048, 4096)
EFFORTS = ("low", "high", "xhigh")  # the reasoning efforts Qwen4's chat template knows, besides off
ENGINE_BINARY = "runtime/superroc"  # superroc/build.sh writes it
ENGINE_IMAGE = "localhost/facthhorium-superroc:rocm7.2.4"
CONTAINER = "facthhorium-qwen4"
CACHE_RAM_BYTES = 32 * 1024 * 1024  # snapshots cannot pin memory under the container's memlock limit
CACHE_HEADROOM_MIB = 512


def read_settings(environ):
    """Validate the Qwen4 settings; exit with a readable message on a bad value."""
    if environ.get("FACTHHORIUM_LORA", "").strip():
        raise SystemExit("FACTHHORIUM_LORA is for Inkling 2 Mini; the Qwen4 backend takes no adapter")
    if environ.get("FACTHHORIUM_PRESET", "").strip():
        raise SystemExit("FACTHHORIUM_PRESET picks an Inkling preset; for Qwen4 use FACTHHORIUM_KV (q8 or f16)")

    def integer(name, default, low, high):
        raw = environ.get(name, "").strip().replace("_", "")
        if not raw:
            return default
        if not raw.isdigit() or not low <= int(raw) <= high:
            raise SystemExit(f"{name}={environ[name]!r} must be an integer from {low} to {high}")
        return int(raw)

    def choice(name, default, allowed):
        value = environ.get(name, "").strip().lower() or default
        if value not in allowed:
            raise SystemExit(f"{name}={environ[name]!r} must be one of {', '.join(allowed)}")
        return value

    kv = choice("FACTHHORIUM_KV", "q8", ("q8", "f16"))
    vision = choice("FACTHHORIUM_VISION", "on", ("on", "off"))
    effort = choice("FACTHHORIUM_REASONING", "high", EFFORTS)
    context = integer("FACTHHORIUM_CONTEXT", TESTED_CONTEXT[kv], 2048, MAX_CONTEXT)
    # the default output limit for requests that name none; Super ROC also caps each reply to the room left
    max_tokens = integer("FACTHHORIUM_MAX_TOKENS", min(32768, context // 2), 1, context - 1)
    # MTP proposes this many tokens per step; 2 is the tested depth, 0 turns the drafter off.
    depth = integer("FACTHHORIUM_DRAFT_DEPTH", 2, 0, 3)
    chunk = integer("FACTHHORIUM_PREFILL_CHUNK", 2048, PREFILL_CHUNKS[0], PREFILL_CHUNKS[-1])
    if chunk not in PREFILL_CHUNKS:
        raise SystemExit(f"FACTHHORIUM_PREFILL_CHUNK={chunk} must be one of {', '.join(map(str, PREFILL_CHUNKS))}")
    return {
        "preset": f"qwen4-xs-{kv}",
        "kv": kv,
        "context": context,
        "tested_context": TESTED_CONTEXT[kv],
        "vision": vision,
        "draft_depth": depth,
        "max_tokens": max_tokens,
        "effort": effort,
        "prefill_chunk": chunk,
    }


def run_tags(settings):
    """The weights name, drafter tag and settings note for the run header."""
    drafter = f"mtp-d{settings['draft_depth']}" if settings["draft_depth"] else "none"
    note = (f"Qwen4 UD-IQ4_XS on Super ROC, {settings['kv'].upper()} KV, vision {settings['vision']}, "
            f"reasoning {settings['effort']}, max_tokens {settings['max_tokens']}, "
            f"prefill chunk {settings['prefill_chunk']}")
    return Path(FILES["model"]).name, drafter, note


def _resolve(relative, what):
    path = Path(relative).expanduser()
    path = path if path.is_absolute() else ROOT / path
    try:
        return path.resolve(strict=True)
    except OSError:
        raise SystemExit(f"Qwen4 needs {what}: {relative} is missing (see README, \"Qwen4 on Super ROC\")")


def free_port():
    with contextlib.closing(socket.socket()) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def engine_command(settings, model_id, port, environ):
    """The podman command that runs Super ROC on 127.0.0.1:port."""
    podman = shutil.which("podman")
    if not podman:
        raise SystemExit("the Qwen4 backend runs Super ROC in a container: install podman")
    binary = _resolve(environ.get("FACTHHORIUM_SUPERROC_BIN", ENGINE_BINARY), "the Super ROC binary (superroc/build.sh)")
    image = environ.get("FACTHHORIUM_SUPERROC_IMAGE", ENGINE_IMAGE)
    needed = ["model", "table"]
    if settings["vision"] == "on":
        needed.append("mmproj")
    if settings["draft_depth"]:
        needed.append("mtp")
    mounts, inside = [], {}
    for key in needed:
        # each file is mounted by its real path, so parameter/ may hold symlinks; both shards share /models
        real = _resolve(FILES[key], Path(FILES[key]).name)
        inside[key] = "/models/" + Path(FILES[key]).name
        mounts += ["-v", f"{real}:{inside[key]}:ro"]
    engine_env = {
        "LFN_PREFILL_CHUNK": str(settings["prefill_chunk"]),
        "FACTHHORIUM_CACHE_HEADROOM_MIB": str(CACHE_HEADROOM_MIB),
    }
    if settings["kv"] == "q8":
        engine_env["FACTHHORIUM_KV_Q8"] = "1"
    speculative = (["--speculative", "mtp", "--mtp-model", inside["mtp"], "--draft-tokens", str(settings["draft_depth"])]
                   if settings["draft_depth"] else ["--speculative", "off"])
    return [
        podman, "run", "--rm", "--name", environ.get("FACTHHORIUM_SUPERROC_CONTAINER", CONTAINER),
        "--network", "host", "--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "keep-groups",
        "--security-opt", "label=disable",
        "-v", f"{binary}:/opt/facthhorium/superroc:ro", *mounts,
        *[arg for key, value in engine_env.items() for arg in ("-e", f"{key}={value}")],
        image, "/opt/facthhorium/superroc", "serve", "llm",
        "-i", "127.0.0.1", "-p", str(port),
        "-m", inside["model"], *(["--mmproj", inside["mmproj"]] if "mmproj" in inside else []),
        "--served-model-name", model_id, "--accept-any-model-name",
        "--context", str(settings["context"]), "--sessions", "1",
        *speculative,
        "--reasoning-effort", settings["effort"], "--max-tokens", str(settings["max_tokens"]),
        "--cache-floor-bytes", "0", "--cache-ram-bytes", str(CACHE_RAM_BYTES),
    ]


def _die_with_parent():
    ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


# If the relay is killed outright (SIGKILL), the engine must not stay behind holding ~25 GB of GPU memory.
# Rootless podman enters its user namespace when it starts, and that credential change clears a parent-death
# signal set on it, so a small bash supervisor holds the signal instead: on SIGTERM (the relay's stop, or the
# relay's death) it stops the container by name, then waits for podman run to return.
SUPERVISOR = ('name=$0; podman=$1; trap "\"$podman\" stop --time 10 \"$name\" >/dev/null 2>&1" TERM INT HUP; '
              '"$@" & child=$!; wait "$child"; status=$?; wait "$child" 2>/dev/null; exit $status')


def supervised(command, environ):
    bash = shutil.which("bash") or "/bin/bash"
    return [bash, "-c", SUPERVISOR, environ.get("FACTHHORIUM_SUPERROC_CONTAINER", CONTAINER), *command]


def remove_container(environ):
    name = environ.get("FACTHHORIUM_SUPERROC_CONTAINER", CONTAINER)
    podman = shutil.which("podman")
    if podman:
        subprocess.run([podman, "rm", "--force", "--time", "5", name], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)


def _get(port, route, timeout=2):
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as connection:
        connection.request("GET", route)
        response = connection.getresponse()
        return response.status, response.read()


def warmup(port, model_id):
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=300)) as connection:
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": "What is 17 plus 25? Answer with the number only."}],
            "max_tokens": 32,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        connection.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        result = json.loads(response.read() or b"{}")
    if response.status != 200 or not result["choices"][0]["message"].get("content"):
        raise RuntimeError(f"Qwen4 warmup failed: {result}")


async def start(settings, model_id, log_path, environ):
    """Start the engine container; return (process, port) once it answers and has warmed up."""
    await asyncio.to_thread(remove_container, environ)  # a container that a killed run left behind
    port = free_port()
    command = engine_command(settings, model_id, port, environ)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} facthhorium qwen4: {' '.join(command)}\n")
        log.flush()
        process = await asyncio.create_subprocess_exec(*supervised(command, environ), stdout=log, stderr=log,
                                                       preexec_fn=_die_with_parent)
    deadline = time.monotonic() + 900
    while True:
        if process.returncode is not None:
            raise RuntimeError(f"Facthhorium (Super ROC) exited during startup with status {process.returncode}; "
                               f"see {log_path}")
        with contextlib.suppress(OSError, http.client.HTTPException):
            status, _ = await asyncio.to_thread(_get, port, "/health")
            if status == 200:
                break
        if time.monotonic() > deadline:
            raise RuntimeError(f"Facthhorium (Super ROC) did not become ready in 15 minutes; see {log_path}")
        await asyncio.sleep(0.5)
    await asyncio.to_thread(warmup, port, model_id)
    return process, port


async def stop(process, environ):
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()  # the supervisor stops the container
        try:
            await asyncio.wait_for(process.wait(), 20)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
    await asyncio.to_thread(remove_container, environ)

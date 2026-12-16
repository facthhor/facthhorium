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
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODEL_ID = "qwen4-35b-a3b"
# The trunk per FACTHHORIUM_WEIGHTS: shard 1 is the model (with its own MTP block, unused: the ggml-org head
# drafts better), shard 2 the per-layer n-gram table, looked up from disk per token (no GPU memory).
#   gsq-iq3xxs  ISTA-DASLab's GSQ-RCO IQ3_XXS (3.25 bpw, per-layer i-quant experts), the default since
#               v0.5.2-preview: 2.4 GiB less GPU memory than UD-IQ4_XS at the same context, about the same decode
#               speed, +1.8% wikitext perplexity. Every trunk's shard 2 is ISTA's BF16 n-gram table (41 GB,
#               lossless, since 2026-12-15; until then Unsloth's IQ4_NL copy): same prompt and decode speed, since
#               Super ROC reads one 4 KiB page per row whatever the format.
#   gsq-iq3s    ISTA-DASLab's GSQ-RCO IQ3_S (2026-12-15; 16.6 GB, 1.0 GiB more than IQ3_XXS): ISTA's wikitext KLD
#               0.085 against IQ3_XXS's 0.113; with an FP4 KV cache it scored better wikitext perplexity than
#               IQ3_XXS with an FP16 cache (6.75 vs 6.78, 2K x 32). Tested with FACTHHORIUM_KV=fp4 only.
#   ud-iq4xs    Unsloth's UD-IQ4_XS, the v0.5.1-preview weights.
WEIGHTS = {
    "gsq-iq3xxs": {
        "model": "parameter/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "table": "parameter/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
    },
    "gsq-iq3s": {
        "model": "parameter/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        "table": "parameter/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf",
    },
    "ud-iq4xs": {
        "model": "parameter/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "table": "parameter/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    },
}
DEFAULT_WEIGHTS = "gsq-iq3xxs"
# Shared by both trunks. Super ROC reads the BF16 projector only.
SHARED_FILES = {
    # v0.6: Qwen's December 7 MTP update (ggml-org Q8_0 sidecar, revision a13293c9b6e0); the earlier head is
    # parameter/mtp-Qwen4-35B-A3B-Q8_0.gguf.
    "mtp": "parameter/mtp-Qwen4-35B-A3B-Q8_0-1207.gguf",
    "mmproj": "parameter/mmproj-Qwen4-35B-A3B-BF16.gguf",
}


def files(settings):
    """Every file the settings' weights name, by role."""
    return {**WEIGHTS[settings["weights"]], **SHARED_FILES}


# The model's own window: 1,048,576 tokens, native (default RoPE, no YaRN; qwen4exp.context_length). Memory sets
# the usable context: the Q8 KV cache takes 12.35 KiB per token, FP4 7.54 KiB (FP16 about twice Q8).
MAX_CONTEXT = 1048576
# The default context per weights and KV format, tested on a 32 GB Radeon 8060S machine with vision and MTP
# depth 2 (2026-12-06): GSQ with Q8 at 327,680 leaves about 4 GiB of system memory available; UD-IQ4_XS with Q8 at
# 225,280 left 2.0-2.2 GB. FP16 was tested to 65,536 on UD-IQ4_XS (GSQ needs less memory than that).
# v0.6 (2026-12-08): GSQ's default is 307,200. The 4,096-token prefill chunk (+20% prefill at 32K) takes 0.56 GiB
# more; 20,480 fewer rows give 0.24 GiB back (net +0.32 GiB against v0.5.4).
# FP4 KV (2026-12-15, FACTHHORIUM_KV=fp4): NVFP4's E2M1 values with an FP16 scale per 16, the format Qwen4 was
# trained for (quantization-aware); 41% smaller than Q8. GSQ at 491,520 left 4.8 GiB available after load and
# 4.5 GiB at the lowest through 4/4 needles at 32K, 131K, 266K and 417K tokens, vision and the tool call; wikitext
# per token against an FP16 cache: +0.0018 nats at 8K (Q8 -0.0006), both within noise
# (qwen4-gate/v06/ENGINE-SWEEP-1215.md).
TESTED_CONTEXT = {
    ("gsq-iq3xxs", "q8"): 307200,
    # rati0's default since 2026-12-15 (chosen for IQ3_XXS at 500K): 512,000 FP4 tokens = a 3.83 GiB pool, 60 MiB more
    # than Q8 at 307,200. Through llama-swap with three sessions, needles 4/4 at 29K, 117K, 351K and 484K tokens;
    # with the pool full, 1.9 GiB of system memory stayed available (the desktop itself held 5-6 GiB).
    ("gsq-iq3xxs", "fp4"): 512000,
    # IQ3_S's extra 1.0 GiB comes out of the KV: 360,448 FP4 tokens + IQ3_S take what 307,200 Q8 + IQ3_XXS do.
    # Gated at 425,984 (vision, tool call, 4/4 needles at 32K, 131K and 351K tokens).
    ("gsq-iq3s", "fp4"): 360448,
    ("gsq-iq3xxs", "f16"): 65536,
    ("ud-iq4xs", "q8"): 225280,
    ("ud-iq4xs", "f16"): 65536,
}
PREFILL_CHUNKS = (512, 1024, 2048, 4096)
EFFORTS = ("low", "high", "xhigh")  # the reasoning efforts Qwen4's chat template knows, besides off
ENGINE_BINARY = "runtime/superroc"  # superroc/build.sh writes it
ENGINE_IMAGE = "localhost/facthhorium-superroc:rocm7.2.4"
CONTAINER = "facthhorium-qwen4"
CACHE_RAM_BYTES = 32 * 1024 * 1024  # snapshots cannot pin memory under the container's memlock limit
# v0.6.2 (g0lden): Super ROC's restart-safe continuation cache on disk (--cache-disk; its docs/KV-CACHE.md, "The
# disk tier"). A conversation's checkpoint (at most one per 2,048 tokens) is written when captured and survives
# the process, so after an unload (rati0's model_yield, a pause, the idle unload) the next turn restores the
# nearest checkpoint and reads at most 2,048 tokens plus its own turn again, instead of the whole conversation.
# A capture is first copied into the RAM cache's pinned pages, and the 32 MiB cap above makes it fail
# (event=snapshot_capture_error what=std::bad_alloc, 2026-12-14, 23,723 tokens), so the tier needs a RAM budget
# and a locked-memory limit that covers it. Those pages stay committed once used. The default user limit is
# 8 MiB and only root raises it (a user@.service LimitMEMLOCK drop-in), so the tier is on only when the hard
# limit allows FACTHHORIUM_CACHE_RAM_GIB (default 4) and FACTHHORIUM_CACHE_DISK is not off. _DIR and _GIB move
# and size the disk side; its entries are evicted by LRU.
CACHE_DISK_DIR = "~/.local/share/g0lden/cache"
CACHE_DISK_GIB = 16
CACHE_DISK_RAM_GIB = 4


def _gib(environ, key, default):
    try:
        return float(environ.get(key, default))
    except ValueError:
        return float(default)


def cache_disk(environ, memlock_hard=None):
    """(host directory, disk bytes, RAM bytes) for --cache-disk, or (None, reason) when it stays off."""
    if environ.get("FACTHHORIUM_CACHE_DISK", "auto").lower() in ("off", "0", "false", "no"):
        return None, "off (FACTHHORIUM_CACHE_DISK)"
    disk = int(_gib(environ, "FACTHHORIUM_CACHE_DISK_GIB", CACHE_DISK_GIB) * 1024 ** 3)
    ram = int(_gib(environ, "FACTHHORIUM_CACHE_RAM_GIB", CACHE_DISK_RAM_GIB) * 1024 ** 3)
    if disk <= 0 or ram <= 0:
        return None, "off (a zero budget)"
    import resource
    if memlock_hard is None:
        memlock_hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)[1]
    if memlock_hard != resource.RLIM_INFINITY and memlock_hard < ram:
        return None, (f"off: the locked-memory limit is {memlock_hard // 1024} KiB and the snapshots need "
                      f"{ram // 2**20} MiB (raise LimitMEMLOCK for the user, see README)")
    directory = Path(environ.get("FACTHHORIUM_CACHE_DISK_DIR", CACHE_DISK_DIR)).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    return (directory, disk, ram), f"on: {directory}, {disk / 2**30:.0f} GiB disk, {ram / 2**30:.0f} GiB pinned RAM"
CACHE_HEADROOM_MIB = 512


def read_settings(environ):
    """Validate the Qwen4 settings; exit with a readable message on a bad value."""
    if environ.get("FACTHHORIUM_LORA", "").strip():
        raise SystemExit("FACTHHORIUM_LORA is for Inkling 2 Mini; the Qwen4 backend takes no adapter")
    if environ.get("FACTHHORIUM_PRESET", "").strip():
        raise SystemExit("FACTHHORIUM_PRESET picks an Inkling preset; for Qwen4 use FACTHHORIUM_KV (q8, fp4 or f16)")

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

    weights = choice("FACTHHORIUM_WEIGHTS", DEFAULT_WEIGHTS, tuple(WEIGHTS))
    # the KV default is q8, or fp4 for weights tested only with it (gsq-iq3s)
    kv = choice("FACTHHORIUM_KV", "q8" if (weights, "q8") in TESTED_CONTEXT else "fp4", ("q8", "fp4", "f16"))
    if (weights, kv) not in TESTED_CONTEXT:
        raise SystemExit(f"FACTHHORIUM_KV={kv} is not tested with FACTHHORIUM_WEIGHTS={weights}")
    vision = choice("FACTHHORIUM_VISION", "on", ("on", "off"))
    effort = choice("FACTHHORIUM_REASONING", "high", EFFORTS)
    context = integer("FACTHHORIUM_CONTEXT", TESTED_CONTEXT[weights, kv], 2048, MAX_CONTEXT)
    # concurrent execution sessions (parallel chats). 1 is the default.
    sessions = integer("FACTHHORIUM_SESSIONS", 1, 1, 4)
    # FACTHHORIUM_KV_SHARED (on by default with 2+ sessions): the sessions share ONE KV pool of FACTHHORIUM_CONTEXT
    # tokens, like llama.cpp's --kv-unified. Each chat may grow to the whole context; together they hold at most
    # that much, and a chat that needs more evicts an idle one (its next turn reads its prompt again). The pool's
    # memory is mapped as chats grow and given back when a session is reset, so small chats leave more RAM free;
    # it never holds more than the full context. Off, upstream Super ROC: every session allocates its own whole
    # FACTHHORIUM_CONTEXT at load (2 sessions at 163840 cost what 1 at 327680 does, and no chat passes 163840).
    shared = choice("FACTHHORIUM_KV_SHARED", "on" if sessions > 1 else "off", ("on", "off"))
    # the default output limit for requests that name none; Super ROC also caps each reply to the room left
    max_tokens = integer("FACTHHORIUM_MAX_TOKENS", min(32768, context // 2), 1, context - 1)
    # MTP proposes this many tokens per step; 2 is the tested depth, 0 turns the drafter off.
    depth = integer("FACTHHORIUM_DRAFT_DEPTH", 2, 0, 3)
    chunk = integer("FACTHHORIUM_PREFILL_CHUNK", 4096, PREFILL_CHUNKS[0], PREFILL_CHUNKS[-1])
    if chunk not in PREFILL_CHUNKS:
        raise SystemExit(f"FACTHHORIUM_PREFILL_CHUNK={chunk} must be one of {', '.join(map(str, PREFILL_CHUNKS))}")
    return {
        "preset": f"qwen4-{weights}-{kv}",
        "weights": weights,
        "kv": kv,
        "context": context,
        "sessions": sessions,
        "kv_shared": shared,
        "tested_context": TESTED_CONTEXT[weights, kv],
        "vision": vision,
        "draft_depth": depth,
        "max_tokens": max_tokens,
        "effort": effort,
        "prefill_chunk": chunk,
    }


def run_tags(settings):
    """The weights name, drafter tag and settings note for the run header."""
    drafter = f"mtp-d{settings['draft_depth']}" if settings["draft_depth"] else "none"
    pool = ""
    if settings.get("sessions", 1) > 1 or settings.get("kv_shared") == "on":
        pool = (f", {settings.get('sessions', 1)} sessions "
                f"{'sharing one KV pool' if settings.get('kv_shared') == 'on' else 'with a KV cache each'}")
    note = (f"Qwen4 {settings['weights']} on Super ROC, {settings['kv'].upper()} KV{pool}, vision {settings['vision']}, "
            f"reasoning {settings['effort']}, max_tokens {settings['max_tokens']}, "
            f"prefill chunk {settings['prefill_chunk']}")
    return Path(files(settings)["model"]).name, drafter, note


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
    mounts, inside, paths = [], {}, files(settings)
    for key in needed:
        # each file is mounted by its real path, so parameter/ may hold symlinks; both shards share /models
        # under the names in parameter/ (the engine finds shard 2 by shard 1's name)
        real = _resolve(paths[key], Path(paths[key]).name)
        inside[key] = "/models/" + Path(paths[key]).name
        mounts += ["-v", f"{real}:{inside[key]}:ro"]
    engine_env = {
        "LFN_PREFILL_CHUNK": str(settings["prefill_chunk"]),
        "FACTHHORIUM_CACHE_HEADROOM_MIB": str(CACHE_HEADROOM_MIB),
        # v0.6 (2026-12-08, Super ROC 0.22.7): upstream's exact Qwen4 recipe (overlapped n-gram reads, MoE epilogue
        # folded into the combine, one-launch attention prep: wikitext PPL and argmax hits bit-identical); sampled
        # requests drafted for the chats decoding now (FACTHHORIUM_MTP_SAMPLED_LIVE, the fork's switch); the F16
        # K-quant routes off (not exact, and no faster on GSQ's i-quant experts).
        "SUPERROC_RECIPE": "family",
        "FACTHHORIUM_MTP_SAMPLED_LIVE": "1",
        # v0.7 (2026-12-16, Super ROC 0.25): the patch puts GSQ's Q5_K and IQ4_XS dense projections on the F16
        # matrix-core route too, so prompts read their dense layers there: +3.4% prefill at 32K/98K, wikitext
        # paired +0.0002 +/- 0.0021 nats (FACTHHORIUM_KQ_DENSE_ALL=0 keeps Q5_K/IQ4_XS on the Q8_1 tiles). The
        # routed K-quant route stays off (GSQ's experts take FACTHHORIUM_IQ_F16).
        "SUPERROC_FN_KQ_DENSE": "1",
        "SUPERROC_FN_KQ_EXPERTS": "0",
        # v0.6.1 (2026-12-10): the model sometimes samples a split of its own text that the tokenizer does not make
        # (`<` `Carried` where re-tokenizing gives `<Car` `ried`); the client sends the reply back as text, so the
        # next turn missed the chat's live state and read the whole conversation again (96 s at 122K). The patch's
        # FACTHHORIUM_REALIGN_REPLY swaps the generated tokens back in when they spell the same bytes, and the turn
        # continues its state. (A turn that still misses now reclaims its own chat's slot instead of evicting
        # another chat; that part needs no switch.)
        "FACTHHORIUM_REALIGN_REPLY": "1",
        # v0.6.1: the n-gram table (11.5 GB on disk) is read one 4 KiB direct page per row, through a row cache.
        # Upstream's cache is direct-mapped, 1,048,576 rows (~88 MB); a 140K-token chat gathers ~1.2M distinct
        # rows, so a chat read again after an eviction or a miss still fetched ~45% of its rows from the SSD.
        # 200 MiB in 8-way LRU sets (2.7M rows, ~112 MB more RAM) serves 98% of such a re-read from memory
        # (verification/v0.6.1-preview.md). Rows stay in their quantized form.
        "FACTHHORIUM_NGRAM_CACHE_MIB": "200",
        "FACTHHORIUM_NGRAM_CACHE_WAYS": "8",
        # v0.6.1 (2026-12-12): Super ROC's MTP draft cutoff. The second draft token is proposed only when the head is
        # at least 70% sure of it; rejected drafts cost a verify row each. Drafts only, so the sampled output keeps
        # its distribution. +2.0% and +3.3% decode on short prompts, equal after a 94K-token prompt
        # (verification/v0.6.1-preview.md). Single-chat decode only: two chats decoding at once ignore it.
        "LFN_MTP_P_MIN": "0.7",
        # 2026-12-12 memory audit: one FACTHHORIUM_MEM line whenever the KV pool or the snapshot pool changes (at most
        # every 500 ms), to find what grows past the full pool's size in long agent runs.
        "FACTHHORIUM_MEM_TRACE": "1",
    }
    # Switches passed through from the launcher's environment while they are measured.
    for name in ("FACTHHORIUM_SNAPSHOT_TRIM", "FACTHHORIUM_MEM_TRACE"):
        if environ.get(name, "").strip():
            engine_env[name] = environ[name].strip()
    if settings["weights"].startswith("gsq-"):
        # GSQ's routed experts (i-quants, Q4_K-Q6_K) read prompts on the F16 matrix-core kernel (the patch's
        # FACTHHORIUM_IQ_F16): +9% prefill at 32K, +13% at 98K. Per token it tracks the experts computed exactly in
        # F32 more closely than the Q8_1 tiles do (verification/v0.6.0-preview.md). Decode is unchanged. Untested
        # on the UD-IQ4_XS trunk, which keeps the Q8_1 tiles.
        engine_env["FACTHHORIUM_IQ_F16"] = "1"
    if settings["kv"] == "q8":
        engine_env["FACTHHORIUM_KV_Q8"] = "1"
    elif settings["kv"] == "fp4":
        engine_env["FACTHHORIUM_KV_FP4"] = "1"
    if settings.get("kv_shared") == "on":
        engine_env["FACTHHORIUM_KV_SHARED"] = "1"
    speculative = (["--speculative", "mtp", "--mtp-model", inside["mtp"], "--draft-tokens", str(settings["draft_depth"])]
                   if settings["draft_depth"] else ["--speculative", "off"])
    disk, why = cache_disk(environ)
    print(f"g0lden: Qwen4 disk cache {why}", file=sys.stderr, flush=True)
    ram_bytes, disk_args, limits = CACHE_RAM_BYTES, [], []
    if disk:
        mounts += ["-v", f"{disk[0]}:/cache:rw"]
        disk_args = ["--cache-disk", "/cache", "--cache-disk-bytes", str(disk[1])]
        ram_bytes, limits = disk[2], ["--ulimit", "memlock=-1:-1"]
    return [
        podman, "run", "--rm", "--name", environ.get("FACTHHORIUM_SUPERROC_CONTAINER", CONTAINER),
        "--network", "host", "--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "keep-groups",
        "--security-opt", "label=disable", *limits,
        "-v", f"{binary}:/opt/facthhorium/superroc:ro", *mounts,
        *[arg for key, value in engine_env.items() for arg in ("-e", f"{key}={value}")],
        image, "/opt/facthhorium/superroc", "serve", "llm",
        "-i", "127.0.0.1", "-p", str(port),
        "-m", inside["model"], *(["--mmproj", inside["mmproj"]] if "mmproj" in inside else []),
        "--served-model-name", model_id, "--accept-any-model-name",
        "--context", str(settings["context"]), "--sessions", str(settings.get("sessions", 1)),
        *speculative,
        "--reasoning-effort", settings["effort"], "--max-tokens", str(settings["max_tokens"]),
        "--cache-floor-bytes", "0", "--cache-ram-bytes", str(ram_bytes),
        *disk_args,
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

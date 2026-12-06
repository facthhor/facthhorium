"""The relay's llama.cpp-style timing lines (rati0's dashboard reads them): the prompt line counts only the tokens
prefilled this request, never the ones the prefix cache held; decode and context are unchanged. No GPU, no Loom.
Run: python3 tests/speed_log_check.py"""
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("FACTHHORIUM_LOG_DIR", tempfile.mkdtemp())
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

# rati0's parser (src-tauri/src/llama_log.rs ms_tokens): `X ms / N tokens`.
LINE = re.compile(r"\| task (\d+) \| +(prompt eval time|eval time) = ([\d.]+) ms / (\d+) tokens")
RELEASE = re.compile(r"\| task (\d+) \| stop processing: n_tokens = (\d+),")

failures = 0


def check(name, ok, detail=""):
    global failures
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    failures += 0 if ok else 1


def run(usage):
    """Feed one streamed reply (3 deltas, then usage, then [DONE]) and return the lines it logged."""
    start = Path(server.LOG_PATH).stat().st_size if Path(server.LOG_PATH).exists() else 0
    timing = server.StreamTiming()
    t0 = 100.0
    events = [{"choices": [{"delta": {"content": "a"}}]},
              {"choices": [{"delta": {"content": "b"}}]},
              {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]},
              {"choices": [], "usage": usage}]
    for i, e in enumerate(events):
        timing.feed(f"data: {json.dumps(e)}\n\n".encode(), t0 + 2.0 + i)
    timing.feed(b"data: [DONE]\n\n", t0 + 6.0)
    timing.record(t0)
    with open(server.LOG_PATH, encoding="utf-8") as f:
        f.seek(start)
        return f.read()


def parsed(text):
    out = {}
    for m in LINE.finditer(text):
        out[m.group(2)] = (float(m.group(3)), int(m.group(4)))
    rel = RELEASE.search(text)
    out["ctx"] = int(rel.group(2)) if rel else None
    return out


server._SPEED["base"] = time.time()

# A turn whose prefix was cached: 90,000 prompt tokens, 89,500 of them from cache.
p = parsed(run({"prompt_tokens": 90000, "completion_tokens": 301,
                "prompt_tokens_details": {"cached_tokens": 89500}}))
check("cached turn: prompt line counts the 500 prefilled tokens", p.get("prompt eval time", (0, 0))[1] == 500, p)
check("cached turn: prefill time is start → first token (2 s)", p.get("prompt eval time", (0, 0))[0] == 2000.0, p)
check("cached turn: decode line unchanged (300 tokens, 2 s)", p.get("eval time") == (2000.0, 300), p)
check("cached turn: context is the whole conversation", p.get("ctx") == 90301, p)

# A cold turn (no details, as an engine without prefix reuse reports it).
p = parsed(run({"prompt_tokens": 14495, "completion_tokens": 69}))
check("cold turn: prompt line counts every prompt token", p.get("prompt eval time", (0, 0))[1] == 14495, p)
check("cold turn: context unchanged", p.get("ctx") == 14564, p)

# Odd usage never breaks the line or goes negative.
p = parsed(run({"prompt_tokens": 1000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 5000}}))
check("cached > prompt: 0 tokens, line still parses", p.get("prompt eval time", (0, 0))[1] == 0 and p.get("ctx") == 1010, p)
p = parsed(run({"prompt_tokens": 1000, "completion_tokens": 10, "prompt_tokens_details": None}))
check("null details: full prompt", p.get("prompt eval time", (0, 0))[1] == 1000, p)
p = parsed(run({"prompt_tokens": 1000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": "x"}}))
check("non-number cached: full prompt", p.get("prompt eval time", (0, 0))[1] == 1000, p)

print("all passed" if failures == 0 else f"{failures} failed")
sys.exit(1 if failures else 0)

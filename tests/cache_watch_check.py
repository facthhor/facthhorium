"""The relay's CacheWatch (why a turn re-read): logs only when reuse falls short or the conversation changes, and
names the cause. No GPU, no Loom. Run: python3 tests/cache_watch_check.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("FACTHHORIUM_LOG_DIR", tempfile.mkdtemp())
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

failures = 0
logged = []
server.log_relay = logged.append


def check(name, ok, detail=""):
    global failures
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if not ok else ""))
    failures += 0 if ok else 1


def stream(reply_events, usage):
    """A streamed reply through StreamTiming; returns its kept reply."""
    timing = server.StreamTiming()
    for i, e in enumerate(reply_events + [{"choices": [], "usage": usage}]):
        timing.feed(f"data: {json.dumps(e)}\n\n".encode(), 1.0 + i)
    timing.feed(b"data: [DONE]\n\n", 9.0)
    return timing


def turn(watch, messages, reply_events, usage, tools=None):
    body = json.dumps({"model": "m", "messages": messages, **({"tools": tools} if tools else {})}).encode()
    ctx = watch.request(body)
    timing = stream(reply_events, usage)
    logged.clear()
    watch.response(ctx, timing.usage, timing.reply)
    return list(logged), timing.reply


def usage(prompt, cached, gen):
    return {"prompt_tokens": prompt, "completion_tokens": gen, "prompt_tokens_details": {"cached_tokens": cached}}


R1 = [{"choices": [{"delta": {"reasoning_content": "think "}}]},
      {"choices": [{"delta": {"reasoning_content": "more"}}]},
      {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "read", "arguments": '{"path":'}}]}}]},
      {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"a.py"}'}}]}, "finish_reason": "tool_calls"}]}]
ECHO1 = {"role": "assistant", "content": None, "reasoning_content": "think more",
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}]}
SYS = {"role": "system", "content": "you are pi"}
U1 = {"role": "user", "content": "fix a.py"}
TOOL1 = {"role": "tool", "tool_call_id": "c1", "content": "print(1)"}
R2 = [{"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]}]

w = server.CacheWatch()
lines, reply = turn(w, [SYS, U1], R1, usage(1000, 0, 50))
check("first conversation, first turn: nothing logged", lines == [], lines)
check("reply kept: reasoning, tool call name and joined arguments",
      reply["reasoning"] == "think more" and reply["tool_calls"][0]["name"] == "read"
      and json.loads(reply["tool_calls"][0]["arguments"]) == {"path": "a.py"} and reply["finish"] == "tool_calls", reply)

lines, _ = turn(w, [SYS, U1, ECHO1, TOOL1], R2, usage(1100, 1049, 5))
check("exact echo, full reuse: nothing logged (tool args compared as JSON, spacing ignored)", lines == [], lines)

echo2 = {"role": "assistant", "content": "done"}
trimmed = dict(ECHO1, reasoning_content="think more ")  # a client that edits reasoning
lines, _ = turn(w, [SYS, U1, trimmed, TOOL1, echo2, {"role": "user", "content": "thanks"}], R2, usage(1200, 300, 5))
check("client changed an earlier message: SHORT, names message 2 (assistant)",
      len(lines) == 1 and "SHORT" in lines[0] and "client changed message 2 (assistant)" in lines[0], lines)

hist = [SYS, U1, trimmed, TOOL1, echo2, {"role": "user", "content": "thanks"}]
cut = [{"choices": [{"delta": {"reasoning_content": "long thought"}, "finish_reason": "length"}]}]
lines, _ = turn(w, hist, cut, usage(1200, 1199, 4096))
check("full reuse after the edit is not logged", lines == [], lines)
hist2 = hist + [{"role": "assistant", "content": None, "reasoning_content": "long thought"},
                {"role": "user", "content": "go on"}]
lines, _ = turn(w, hist2, R2, usage(5300, 4096, 5))
check("previous reply cut by max_tokens is named", len(lines) == 1 and "cut by max_tokens" in lines[0]
      and "SHORT" in lines[0], lines)

other = [{"role": "system", "content": "you are the judge"}, {"role": "user", "content": "score it"}]
lines, _ = turn(w, other, R2, usage(800, 0, 5))
check("a second conversation is logged as a switch, not SHORT", len(lines) == 1 and "SHORT" not in lines[0], lines)
back = hist2 + [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]
lines, _ = turn(w, back, R2, usage(5320, 0, 5))
check("back on the first: SHORT, names the other conversation",
      len(lines) == 1 and "SHORT" in lines[0] and "used the engine since" in lines[0], lines)

lines, _ = turn(w, back + [{"role": "assistant", "content": "dXne"}, {"role": "user", "content": "ok"}], R2,
                usage(5340, 12, 5))
check("echo content differs from the stream: named with the first differing char",
      len(lines) == 1 and "content differs: char 1" in lines[0], lines)

check("bad bodies are ignored", w.request(b"not json") is None and w.request(b'{"messages": []}') is None)
w.response(None, {"prompt_tokens": 5}, {})
check("a response without a request context is ignored", True)

print(f"{failures} failure(s)")
sys.exit(1 if failures else 0)

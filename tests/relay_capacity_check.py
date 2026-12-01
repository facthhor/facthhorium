"""Relay handling of Loom's memory-budget refusal (HTTP 503 "insufficient completion capacity"), against a fake
upstream socket: no GPU, no Loom. Run: python3 tests/relay_capacity_check.py"""
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("FACTHHORIUM_LOG_DIR", tempfile.mkdtemp())
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

CAPACITY = json.dumps({"message": "retained state leaves insufficient completion capacity; release a checkpoint, lower "
                       "max_tokens, or use elastic backing with a larger memory budget",
                       "type": "loom_request_error", "code": "RESOURCE_EXHAUSTED"}).encode()
OTHER = json.dumps({"message": "server is draining", "type": "loom_request_error", "code": "UNAVAILABLE"}).encode()
OK = b'{"choices":[]}'


def http(status, body):
    reason = {200: "OK", 500: "Internal Server Error", 503: "Service Unavailable"}[status]
    return f"HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body


async def scenario(replies, max_tokens):
    """Run one client request through server.relay; `replies` answers successive upstream requests."""
    seen = []
    with tempfile.TemporaryDirectory() as tmp:
        sock = str(Path(tmp) / "api.sock")

        async def upstream(reader, writer):
            header = await reader.readuntil(b"\r\n\r\n")
            size = int([l for l in header.split(b"\r\n") if l.lower().startswith(b"content-length:")][0].split(b":")[1])
            payload = json.loads(await reader.readexactly(size))
            seen.append(payload.get("max_tokens"))
            writer.write(replies[min(len(seen), len(replies)) - 1])
            await writer.drain()
            writer.close()

        loom = await asyncio.start_unix_server(upstream, sock)
        front = await asyncio.start_server(lambda r, w: server.relay(sock, r, w), "127.0.0.1", 0)
        port = front.sockets[0].getsockname()[1]
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": max_tokens}).encode()
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        await writer.drain()
        answer = await reader.read()
        writer.close()
        front.close()
        loom.close()
    status = int(answer.split(b" ", 2)[1])
    return status, answer.split(b"\r\n\r\n", 1)[1], seen


def check(name, got, want):
    print(("ok  " if got == want else "FAIL"), name, got if got != want else "")
    return got == want


async def main():
    good = True
    s, b, seen = await scenario([http(503, CAPACITY), http(200, OK)], 77000)
    good &= check("retry at 32768 succeeds", (s, b, seen), (200, OK, [77000, 32768]))
    s, b, seen = await scenario([http(503, CAPACITY), http(503, CAPACITY), http(200, OK)], 77000)
    good &= check("second retry at 8192 succeeds", (s, b, seen), (200, OK, [77000, 32768, 8192]))
    s, b, seen = await scenario([http(503, CAPACITY)], 77000)
    good &= check("still refused -> context refusal", (s, seen), (400, [77000, 32768, 8192]))
    good &= check("message Pi reads as overflow", b"exceeds the available context size" in b, True)
    s, b, seen = await scenario([http(503, CAPACITY), http(200, OK)], 16000)
    good &= check("16000 skips the 32768 cap", (s, seen), (200, [16000, 8192]))
    s, b, seen = await scenario([http(503, CAPACITY)], 4096)
    good &= check("small max_tokens -> context refusal at once", (s, seen), (400, [4096]))
    s, b, seen = await scenario([http(503, OTHER)], 77000)
    good &= check("other 503 passes through", (s, b, seen), (503, OTHER, [77000]))
    s, b, seen = await scenario([http(503, CAPACITY), http(500, OTHER)], 77000)
    good &= check("other error on retry passes through", (s, b, seen), (500, OTHER, [77000, 32768]))
    sys.exit(0 if good else 1)


asyncio.run(main())

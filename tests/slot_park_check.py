"""Relay slot actions for rati0's model_yield (save in place, park, restore), against a fake Loom control API on a
unix socket: no GPU, no Loom. Run: python3 tests/slot_park_check.py"""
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

GiB = 2**30


class FakeLoom:
    """The routes park/restore use, with Loom's residency rules: activate/deactivate need admission drained."""

    def __init__(self, image_active):
        self.admission, self.weights, self.image = "open", True, image_active
        self.routes = []

    def committed(self):
        return int((16 if self.weights else 0) * GiB + (0.5 if self.image else 0) * GiB + 1.3 * GiB)

    def status(self):
        loom = {"pool": "pool", "parameter_operation": "idle",
                "parameters": {"primary": {"active": self.weights}, "image": {"active": self.image}},
                "status": {"admission": self.admission}}
        return {"data": [{"id": server.MODEL_ID, "loom": loom}],
                "server": {"resources": {"pools": [{"memory": {"retained": {
                    "committed_bytes": self.committed(), "releasing_bytes": 0}}}]}}}

    def answer(self, method, route, payload):
        if route == "/v1/status":
            return 200, self.status()
        self.routes.append(route + (":image" if payload.get("component") == "image" else ""))
        if route == "/v1/chat/completions":
            if self.admission != "open":
                return 503, {"error": "drained"}
            return 200, {"choices": [{"message": {"content": "ok"}}],
                         "usage": {"prompt_tokens": 49167, "completion_tokens": 16}}
        if route == "/v1/models/drain":
            self.admission = "drained"
        elif route == "/v1/models/undrain":
            self.admission = "open"
        elif route in ("/v1/models/deactivate", "/v1/models/activate"):
            if self.admission != "drained":
                return 409, {"error": "admission open"}
            on = route.endswith("/activate")
            if payload.get("component") == "image":
                self.image = on
            else:
                self.weights = on
        elif route != "/v1/pools/trim":
            return 404, {}
        return 200, {}

    async def handle(self, reader, writer):
        header = await reader.readuntil(b"\r\n\r\n")
        method, route = header.split(b" ", 2)[:2]
        sizes = [l for l in header.split(b"\r\n") if l.lower().startswith(b"content-length:")]
        body = await reader.readexactly(int(sizes[0].split(b":")[1])) if sizes else b""
        status, data = self.answer(method.decode(), route.decode(), json.loads(body) if body else {})
        raw = json.dumps(data).encode()
        writer.write(f"HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {len(raw)}\r\n"
                     f"Connection: close\r\n\r\n".encode() + raw)
        await writer.drain()
        writer.close()


async def call(port, route, payload):
    body = json.dumps(payload).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"POST {route} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                 f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    await writer.drain()
    answer = await reader.read()
    writer.close()
    head, _, rest = answer.partition(b"\r\n\r\n")
    return int(head.split(b" ", 2)[1]), json.loads(rest)


def check(name, got, want):
    print(("ok  " if got == want else "FAIL"), name, got if got != want else "")
    return got == want


async def main():
    good = True
    with tempfile.TemporaryDirectory() as tmp:
        sock = str(Path(tmp) / "api.sock")
        loom = FakeLoom(image_active=True)
        upstream = await asyncio.start_unix_server(loom.handle, sock)
        front = await asyncio.start_server(lambda r, w: server.relay(sock, r, w), "127.0.0.1", 0)
        port = front.sockets[0].getsockname()[1]
        server._SLOTS["context"] = 186388

        s, j = await call(port, "/slots/0?action=save", {"filename": "pause-x.bin"})
        good &= check("save without in_place is refused as before", (s, j["error"]["code"]), (501, 501))
        s, j = await call(port, "/slots/0?action=save", {"filename": "yield-a.bin", "in_place": True})
        good &= check("save in place", (s, j["n_saved"], j["in_place"], j["n_written"]), (200, 186388, True, 0))

        s, j = await call(port, "/slots/0?action=park", {})
        good &= check("park releases weights + projector", (s, j["parked"], round(j["released_bytes"] / GiB, 1)),
                      (200, True, 16.5))
        good &= check("park order", loom.routes, ["/v1/models/drain", "/v1/models/deactivate",
                                                  "/v1/models/deactivate:image", "/v1/pools/trim"])
        good &= check("parked state", (loom.admission, loom.weights, server._SLOTS["parked"]), ("drained", False, True))

        loom.routes.clear()
        s, j = await call(port, "/slots/0?action=restore", {"filename": "yield-a.bin"})
        good &= check("restore in place", (s, j["n_restored"], j["in_place"]), (200, 186388, True))
        good &= check("restore loads weights, then reopens", loom.routes, ["/v1/models/activate", "/v1/models/undrain"])
        good &= check("restored state", (loom.admission, loom.weights, server._SLOTS["parked"]), ("open", True, False))
        s, j = await call(port, "/slots/0?action=restore", {"filename": "yield-a.bin"})
        good &= check("a second restore of the same save is 404", s, 404)

        await call(port, "/slots/0?action=park", {})
        loom.routes.clear()
        s, j = await call(port, "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        good &= check("chat while parked reopens admission first", (s, loom.routes),
                      (200, ["/v1/models/undrain", "/v1/chat/completions"]))
        good &= check("and leaves the weights to load on demand", (loom.weights, server._SLOTS["parked"]), (False, False))
        good &= check("a non-streamed answer's usage is what a save reports", server._SLOTS["context"], 49183)

        await call(port, "/slots/0?action=park", {})
        s, j = await call(port, "/slots/0?action=restore", {"filename": "never-saved.bin"})
        good &= check("restore of an unknown save: 404, engine reopened", (s, loom.admission), (404, "open"))
        s, j = await call(port, "/slots/0?action=erase", {"filename": "x"})
        good &= check("other actions: 501", s, 501)
        front.close()
        upstream.close()
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    asyncio.run(main())

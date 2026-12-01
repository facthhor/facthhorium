#!/usr/bin/env python3
"""Download selected tensors of a remote GGUF with HTTP range requests into a small local GGUF.

    python3 tools/fetch_tensors.py [OUT.gguf] [--url URL] [--pattern REGEX]

The default fetches the BF16 attention projections (attn_q, attn_k, attn_v and attn_output of all 24
blocks, about 0.9 GB) from ggml-org/Inkling-2-Mini-GGUF at a pinned revision. tools/lora_merge.py
merges an adapter into these BF16 values before re-quantizing: the target GGUFs store the attention
projections as Q8_0, and an adapter's change (about 0.15% of a weight) is smaller than a Q8_0 step,
so adding it to the Q8_0 values and rounding again would discard almost all of it. The Q8_0 tensors
of UD-Q4_K_M and UD-Q4_K_XL are byte-identical to ggml-org's Q8_0 quantization of this BF16 file;
lora_merge.py checks that for every tensor it uses.

Standard library only. Resumes per tensor: an interrupted run keeps nothing, a rerun starts over.
"""
import argparse
import re
import struct
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lora_merge import Gguf  # noqa: E402

DEFAULT_URL = ("https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/"
               "0bdc580634ceac4c4d921f452777bf44228de9af/Inkling-2-Mini-BF16.gguf")
DEFAULT_PATTERN = r"blk\.\d+\.attn_(q|k|v|output)\.weight"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "parameter" / "Inkling-2-Mini-attn-BF16.gguf"
TYPE_BYTES = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34)}  # ggml type: (block values, block bytes)
HEADER_BYTES = 32 << 20


def fetch(url, first, last, attempts=5):
    for attempt in range(attempts):
        try:
            request = Request(url, headers={"Range": f"bytes={first}-{last}", "User-Agent": "facthhorium-fetch"})
            with urlopen(request, timeout=120) as response:
                data = response.read()
            if len(data) == last - first + 1:
                return data
            raise OSError(f"short read {len(data)} of {last - first + 1}")
        except OSError as exc:
            if attempt == attempts - 1:
                raise
            print(f"  retry after {exc}", flush=True)
            time.sleep(2 * (attempt + 1))


def gguf_string(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, architecture, tensors):
    """tensors: list of (name, dims, ggml_type, bytes). One KV (general.architecture), 32-byte alignment."""
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 1)
    header += gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string(architecture)
    offset, infos = 0, b""
    for name, dims, ggml_type, data in tensors:
        infos += gguf_string(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        infos += struct.pack("<IQ", ggml_type, offset)
        offset += (len(data) + 31) // 32 * 32
    head = header + infos
    head += b"\0" * (-len(head) % 32)
    partial = Path(str(path) + ".partial")
    with open(partial, "wb") as f:
        f.write(head)
        for _, _, _, data in tensors:
            f.write(data)
            f.write(b"\0" * (-len(data) % 32))
    partial.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", nargs="?", default=str(DEFAULT_OUT))
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--pattern", default=DEFAULT_PATTERN, help="regular expression for tensor names (full match)")
    args = p.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    head = out.with_name(out.name + ".header")
    head.write_bytes(fetch(args.url, 0, HEADER_BYTES - 1))
    try:
        remote = Gguf(head)
    except (struct.error, UnicodeDecodeError) as exc:
        raise SystemExit(f"could not read the GGUF header in the first {HEADER_BYTES >> 20} MiB: {exc}")
    finally:
        head.unlink(missing_ok=True)
    pattern = re.compile(args.pattern)
    names = sorted((n for n in remote.tensors if pattern.fullmatch(n)), key=lambda n: remote.tensors[n][2])
    if not names:
        raise SystemExit(f"no tensor matches {args.pattern!r}")
    tensors, total = [], 0
    for i, name in enumerate(names, 1):
        dims, ggml_type, offset = remote.tensors[name]
        if ggml_type not in TYPE_BYTES:
            raise SystemExit(f"{name} has ggml type {ggml_type}; supported: F32, F16, BF16, Q8_0")
        values, block_bytes = TYPE_BYTES[ggml_type]
        count = 1
        for d in dims:
            count *= d
        size = count // values * block_bytes
        tensors.append((name, dims, ggml_type, fetch(args.url, offset, offset + size - 1)))
        total += size
        print(f"[{i}/{len(names)}] {name} {size >> 20} MiB ({total >> 20} MiB)", flush=True)
    write_gguf(out, str(remote.meta.get("general.architecture", "")), tensors)
    print(f"wrote {out} ({len(tensors)} tensors, {total >> 20} MiB)")


if __name__ == "__main__":
    main()

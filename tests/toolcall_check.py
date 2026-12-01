#!/usr/bin/env python3
"""Check the tool-call JSON validator and the lenient call builder in program/control.loom.

    python3 tests/toolcall_check.py [--loom-test PATH] [--fuzz N] [--keep DIR]

Builds a Loom test module from the functions it needs (taken from program/control.loom as they
are), adds one check.case per input, and runs it with loom-test (hrx-loom's tools; pass its path
with --loom-test or put it on PATH). Expected results come from Python:

  * iree_accepts() ports the runtime's JSON parser (iree/base/internal/json.c as used by the
    members_range import): comments, trailing commas, a byte-order mark, 128 nesting levels.
  * strict_accepts() is the subset @jv_valid implements. The script first checks on every input
    that strict_accepts() implies iree_accepts(): a body the validator passes never fails the
    strict parser.
  * lenient_call() is the call @ink_lenient_call writes for a body the validator rejects.
"""
import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTROL = ROOT / "program" / "control.loom"

# ---------------------------------------------------------------------------------------------
# Python references


class Bad(Exception):
    pass


def utf8_strict_ok(data):
    try:
        data.decode("utf-8", errors="strict")  # RFC 3629: no overlongs, surrogates or > U+10FFFF
        return True
    except UnicodeDecodeError:
        return False


class Parser:
    def __init__(self, data, comments):
        self.s, self.i, self.comments = data, 0, comments

    def ws(self):
        while True:
            while self.i < len(self.s) and self.s[self.i] in b" \t\n\r":
                self.i += 1
            if self.comments and self.s[self.i:self.i + 2] == b"//":
                j = self.s.find(b"\n", self.i + 2)
                self.i = len(self.s) if j < 0 else j + 1
                continue
            if self.comments and self.s[self.i:self.i + 2] == b"/*":
                j = self.s.find(b"*/", self.i + 2)
                if j < 0:
                    raise Bad("unterminated comment")
                self.i = j + 2
                continue
            return

    def peek(self):
        return self.s[self.i] if self.i < len(self.s) else None

    def string(self):
        if self.peek() != 0x22:
            raise Bad("missing string")
        i = self.i + 1
        while i < len(self.s):
            c = self.s[i]
            if c == 0x22:
                self.i = i + 1
                return
            if c < 0x20:
                raise Bad("control")
            if c == 0x5C:
                if i + 1 >= len(self.s):
                    raise Bad("escape")
                i += 1
                e = self.s[i]
                if e == ord("u"):
                    if i + 4 >= len(self.s):
                        raise Bad("truncated unicode")
                    if not all(chr(h) in "0123456789abcdefABCDEF" for h in self.s[i + 1:i + 5]):
                        raise Bad("hex")
                    i += 4
                elif e not in b'"\\/bfnrt':
                    raise Bad("escape code")
            i += 1
        raise Bad("unterminated string")

    def number(self):
        s, i = self.s, self.i
        digit = lambda k: k < len(s) and 48 <= s[k] <= 57
        if i < len(s) and s[i] == 0x2D:
            i += 1
            if i >= len(s):
                raise Bad("minus")
        if i < len(s) and s[i] == 0x30:
            i += 1
        else:
            if not digit(i):
                raise Bad("number")
            while digit(i):
                i += 1
        if i < len(s) and s[i] == 0x2E:
            i += 1
            if not digit(i):
                raise Bad("fraction")
            while digit(i):
                i += 1
        if i < len(s) and s[i] in b"eE":
            i += 1
            if i < len(s) and s[i] in b"+-":
                i += 1
            if not digit(i):
                raise Bad("exponent")
            while digit(i):
                i += 1
        self.i = i

    def value(self, depth):
        self.ws()
        c = self.peek()
        if c is None:
            raise Bad("expected value")
        if c == 0x22:
            return self.string()
        if c in (0x7B, 0x5B):
            if depth >= 128:
                raise Bad("depth")
            return self.container(depth)
        for word in (b"true", b"false", b"null"):
            if c == word[0]:
                if self.s[self.i:self.i + len(word)] != word:
                    raise Bad("keyword")
                self.i += len(word)
                return
        if c == 0x2D or 48 <= c <= 57:
            return self.number()
        raise Bad("expected value")

    def container(self, depth):
        close = 0x7D if self.s[self.i] == 0x7B else 0x5D
        is_object = close == 0x7D
        self.i += 1
        self.ws()
        while self.i < len(self.s):
            if self.peek() == close:
                break
            if is_object:
                self.string()
                self.ws()
                if self.peek() != 0x3A:
                    raise Bad("separator")
                self.i += 1
            self.value(depth + 1)
            self.ws()
            if self.peek() != 0x2C:
                break
            self.i += 1
            self.ws()
        if self.peek() != close:
            raise Bad("missing close")
        self.i += 1


def iree_accepts(data):
    """members_range(text): UTF-8 (lenient decoder, accepted here when strictly valid), a top-level
    object or array, nothing after it but whitespace and comments."""
    text = data[3:] if data[:3] == b"\xef\xbb\xbf" else data
    if not utf8_strict_ok(data):
        return None  # the runtime's decoder is laxer than RFC 3629; not decided here
    p = Parser(text, comments=True)
    try:
        p.ws()
        if p.peek() not in (0x7B, 0x5B):
            return False
        p.value(0)
        p.ws()
        return p.i == len(text)
    except Bad:
        return False


def strict_accepts(data):
    if not utf8_strict_ok(data):
        return False
    p = Parser(data, comments=False)
    try:
        p.ws()
        if p.peek() not in (0x7B, 0x5B):
            return False
        p.value(0)
        p.ws()
        return p.i == len(data)
    except Bad:
        return False


def value_end(data, begin):
    """control.loom @json_value_end: end of the first balanced object/array, or len(data)."""
    depth, in_string, escaped = 0, False, False
    for i in range(begin, len(data)):
        c = data[i]
        if in_string:
            if escaped:
                escaped = False
            elif c == 0x5C:
                escaped = True
            elif c == 0x22:
                in_string = False
            continue
        if c == 0x22:
            in_string = True
        elif c in (0x7B, 0x5B):
            depth += 1
        elif c in (0x7D, 0x5D):
            depth -= 1
            if depth == 0:
                return i + 1
    return len(data)


def json_escape(raw):
    out = bytearray()
    for c in raw:
        if c in (0x22, 0x5C):
            out += bytes([0x5C, c])
        elif c == 0x0A:
            out += b"\\n"
        elif c == 0x0D:
            out += b"\\r"
        elif c == 0x09:
            out += b"\\t"
        elif c < 0x20:
            out += b" "
        else:
            out.append(c)
    return bytes(out)


def jv_space(data, i):
    while i < len(data) and data[i] in b" \t\n\r":
        i += 1
    return i


def lenient_call(data):
    name, after_name = None, 0
    at = data.find(b'"name"')
    if at >= 0:
        p = jv_space(data, at + 6)
        if p < len(data) and data[p] == 0x3A:
            v = jv_space(data, p + 1)
            if v < len(data) and data[v] == 0x22:
                probe = Parser(data, comments=False)
                probe.i = v
                try:
                    probe.string()
                    if utf8_strict_ok(data[v:probe.i]) and probe.i > v + 2:
                        name, after_name = data[v + 1:probe.i - 1], probe.i
                except Bad:
                    pass
    start = after_name if name is not None else 0
    found = [(data.find(k, start), k) for k in (b'"args"', b'"arguments"')]
    a = next(((i, k) for i, k in found if i >= 0), None)
    begin, end = 0, len(data)
    if a:
        p = jv_space(data, a[0] + len(a[1]))
        v = jv_space(data, p + 1)
        if p < len(data) and data[p] == 0x3A and v < len(data):
            begin, end = v, value_end(data, v)
    return (b'{"type":"function","function":{"name":"' + (name if name is not None else b"malformed_tool_call")
            + b'","arguments":"' + json_escape(data[begin:end]) + b'"}}')


# ---------------------------------------------------------------------------------------------
# Inputs

BASES = [
    b'{"name":"bash","args":{"command":"ls -la ~/src","timeout":120}}',
    b'{"name": "write", "args": {"path": "game/main.js", "content": "const a = [1, 2.5e-3, -0, true];\\n\\"q\\" \\u00e9"}}',
    b'{"name":"edit","args":{"path":"a.py","edits":[{"oldText":"x = 1","newText":"x = 2"},{"oldText":"","newText":"\\t"}]}}',
    '{"name":"read","arguments":{"path":"notes/café 漢字 \U0001f600.md","offset":0,"limit":null}}'.encode(),
    b'[{"a":[[],{}]},1,-2.5E+10,"s",false,null]',
]
CASES = [
    b'{"name":"bash","args":{"command":"ls"}',          # the 11-29 failure shape: missing }
    b'{"name":"write","args":{"path":"a","content":"x"',
    b'{"name":"write","args":{"content":"say "hi""}}',  # unescaped quotes
    b'{"name":"bash","args":{"command":"ls"}}}',         # balanced first, stray } after (cut earlier)
    b'{"name":"bash","args":{"a":1,},}', b'[1,2,]', b'{}', b'[]', b'{ }', b'{"a":}', b'{"a" 1}',
    b'{,}', b'[,]', b'{"a":1 "b":2}', b'{"a":tru}', b'{"a":trueX}', b'{"a":nul}', b'{"a":nulls}',
    b'{"a":01}', b'{"a":-}', b'{"a":1.}', b'{"a":.5}', b'{"a":1e}', b'{"a":1e+}', b'{"a":-0.0e-0}',
    b'{"a":+1}', b'{"a":"\\x"}', b'{"a":"\\u12"}', b'{"a":"\\u12G4"}', b'{"a":"\\uABCD"}',
    b'{"a":"tab\there"}', b'{"a":"line\nbreak"}', b'{"a":"\x7f"}', b'{"a":"\xc3\xa9"}', b'{"a":"\xc3"}',
    b'{"a":"\xc0\x80"}', b'{"a":"\xed\xa0\x80"}', b'{"a":"\xf4\x90\x80\x80"}', b'{"a":"\xf0\x9f\x98\x80"}',
    b'{"a":"\xe0\x9f\xbf"}', b'{"a":"\xef\xbf\xbd"}', b'{"a":"\xff"}', b'\xef\xbb\xbf{"a":1}',
    b'{"a":1}//c', b'{"a":/*c*/1}', b'{"a":1}\x0b', b'\x0c{"a":1}', b' \t\r\n{"a":1} \n', b'{"a":1}x',
    b'1', b'"s"', b'true', b'', b'   ', b'{"name":"","args":{}', b'{"name":5,"args":{}',
    b'{"name":"a\\"b","args":{"x":1}', b'{"nme":"x",}}', b'{"name":"bash","args":', b'{"name":"bash","args" {"a":1}',
    b'{"name":"bash","arguments":"ls"', b'{"args":{"name":"inner"},"name":"outer"',
    b'[' * 127 + b']' * 127, b'[' * 128 + b']' * 128, b'[' * 129 + b']' * 129,
    b'{"a":' * 127 + b'1' + b'}' * 127, b'{"a":' * 128 + b'1' + b'}' * 128, b'{"a":' * 129 + b'1' + b'}' * 129,
]
ALPHABET = b'{}[]":,\\ \n\t01-.eE+tfnulrsa\xc3\xa9\xe6\xbc\xa2'


def fuzz(n, seed=1130):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        s = bytearray(rng.choice(BASES))
        for _ in range(rng.choice((1, 1, 1, 2, 3))):
            op, k = rng.randrange(4), rng.randrange(len(s) + 1)
            if op == 0 and s:
                del s[min(k, len(s) - 1)]
            elif op == 1:
                s[k:k] = bytes([rng.choice(ALPHABET)])
            elif op == 2 and s:
                k = min(k, len(s) - 1)
                s[k:k] = s[k:k + 1]
            elif s:
                s = s[:k]  # truncation, as when a call is cut short
        out.append(bytes(s))
    return out


# ---------------------------------------------------------------------------------------------
# Loom test module


def definitions(source):
    """symbol -> source text, for func.def / func.decl / global.rodata.def at top level."""
    defs, lines, i = {}, source.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"(func\.def(?: \w+)* |func\.decl(?: import\(\"\w+\"\))? |global\.rodata\.def )@(\w+)", line)
        if not m:
            i += 1
            continue
        name = m.group(2)
        if line.startswith("func.def"):
            j = i
            while lines[j] != "}":
                j += 1
            defs[name] = "\n".join(lines[i:j + 1])
            i = j + 1
        else:
            defs[name] = line
            i += 1
    return defs


def closure(defs, roots):
    need, todo = set(), list(roots)
    while todo:
        name = todo.pop()
        if name in need:
            continue
        need.add(name)
        todo += [r for r in re.findall(r"@(\w+)", defs[name]) if r in defs and r != name]
    return need


def hexbytes(data):
    return data.hex()


INVOKE, END, MODEL = b"<|content_invoke_tool_json|>", b"<|end_message|>", b"<|message_model|>"
PARSE_CASES = [  # (response, truncated): every body malformed, so the strict parser must never run
    (MODEL + b"bash" + INVOKE + b'{"name":"bash","args":{"command":"ls"}' + END, 0),
    (b"thinking..." + MODEL + b"write" + INVOKE + b' \n{"name":"write","args":{"path":"a","content":"x"\n ' + END, 0),
    (MODEL + b"a" + INVOKE + b'{"name":"a","args":{"x":1}' + END + MODEL + b"b" + INVOKE + b'{"name":"b","args":{"y":[1,}' + END, 0),
    (MODEL + b"a" + INVOKE + b'{"name":"a","args":{"x":"say "hi""}}' + END, 0),
    (MODEL + b"a" + INVOKE + b'{"name":"a","args":{"x":1}', 0),   # no end marker, not truncated: kept
    (MODEL + b"a" + INVOKE + b'{"name":"a","args":{"x":1}', 1),   # truncated: dropped
    (MODEL + b"a" + INVOKE + b'{"nme":"a",,}' + END, 0),
]


def text_space(c):
    return c == 32 or 9 <= c <= 13


def parse_tools(response, truncated):
    """control.loom @parse_tools for responses whose call bodies are all malformed."""
    calls, pos = [], 0
    while True:
        inv = response.find(INVOKE, pos)
        if inv < 0:
            break
        body = inv + len(INVOKE)
        end = response.find(END, body)
        if end < 0 and truncated:
            break
        nxt = response.find(MODEL, body)
        raw_end = min(e for e in (end, nxt, len(response)) if e >= 0)
        jb = body
        while jb < raw_end and text_space(response[jb]):
            jb += 1
        je_text = raw_end
        while je_text > jb and text_space(response[je_text - 1]):
            je_text -= 1
        je = value_end(response[:je_text], jb)
        assert not strict_accepts(response[jb:je]), "PARSE_CASES must be malformed"
        calls.append(lenient_call(response[jb:je_text]))
        pos = end + len(END) if end >= 0 else raw_end
    return b"[" + b",".join(calls) + b"]"


def stub(decl):
    """A func.def standing in for an imported function: zeros, or the first buffer argument."""
    m = re.match(r'func\.decl import\("\w+"\) @(\w+)\((.*?)\)(?: -> \((.*)\))?\s*$', decl)
    name, args, results = m.group(1), m.group(2), m.group(3)
    params = [a.split(":")[0].strip() for a in args.split(",") if a.strip()]
    types = [a.split(":")[1].strip() for a in args.split(",") if a.strip()]
    head = decl.replace("func.decl", "func.def", 1).replace(f'import("{decl.split(chr(34))[1]}") ', "")
    if not results:
        return head + " {\n  func.return\n}"
    lines, values = [], []
    buffer_arg = next((p for p, t in zip(params, types) if t == "buffer"), None)
    # Results depend on the first input byte (never 0x7f in these tests), so the compiler cannot
    # fold them into constants that contradict assumptions in code the tests do not reach.
    if buffer_arg:
        lines += ["  %s_c0 = index.constant 0 : offset", f"  %s_byte = buffer.load.i8.u {buffer_arg}[%s_c0]",
                  "  %s_mark = scalar.constant 127 : i32", "  %s_hit = scalar.cmpi eq, %s_byte, %s_mark : i32"]
    for k, t in enumerate(r.strip() for r in results.split(",")):
        if t == "buffer":
            values.append(buffer_arg)
        elif t.startswith("f"):
            lines.append(f"  %r{k} = scalar.constant 0.0 : {t}")
            values.append(f"%r{k}")
        else:
            # members(schemas) reports one tool so parse_tools runs; members_range reports nothing,
            # so a malformed body that reached the strict parser would lose its call and fail.
            v = {"i32": 2, "i64": 1 if name == "members" else 0}.get(t, 0)
            lines.append(f"  %r{k}_a = scalar.constant {v} : {t}")
            if buffer_arg:
                lines.append(f"  %r{k}_b = scalar.constant {v + 1} : {t}")
                lines.append(f"  %r{k} = scf.select %s_hit, %r{k}_b, %r{k}_a : {t}")
                values.append(f"%r{k}")
            else:
                values.append(f"%r{k}_a")
    types_out = ", ".join(r.strip() for r in results.split(","))
    return head + " {\n" + "\n".join(lines) + f"\n  func.return {', '.join(values)} : {types_out}\n}}"


def build_module(defs, valid_inputs, lenient_inputs):
    roots = ["jv_valid", "ink_lenient_call", "equal", "slice", "parse_tools"]
    parts = [stub(defs[n]) if defs[n].startswith("func.decl import") else defs[n]
             for n in sorted(closure(defs, roots), key=lambda n: SOURCE.index(defs[n]))]
    parts.append('global.rodata.def @tp_schemas = bytes("5b7b7d5d")')
    for k, (response, truncated) in enumerate(PARSE_CASES):
        parts.append(f'global.rodata.def @tp_{k} = bytes("{hexbytes(response)}")')
        parts.append(f'global.rodata.def @tp_want_{k} = bytes("{hexbytes(parse_tools(response, truncated))}")')
        parts.append(f"""func.def @tp_run_{k}() -> (i32) {{
  %schemas = global.load @tp_schemas : buffer
  %t = global.load @tp_{k} : buffer
  %want = global.load @tp_want_{k} : buffer
  %truncated = scalar.constant {truncated} : i64
  %got = func.call @parse_tools(%schemas, %t, %truncated) : (buffer, buffer, i64) -> (buffer)
  %same = func.call @equal(%got, %want) : (buffer, buffer) -> (i1)
  %w = scalar.extui %same : i1 to i32
  func.return %w : i32
}}
check.case @parse_{k} {{
  %actual = func.call @tp_run_{k}() : () -> (i32)
  %expected = check.literal value(1) : i32
  check.expect.equal actual(%actual) expected(%expected) : i32
  check.return
}}""")
    for k, data in enumerate(valid_inputs):
        parts.append(f'global.rodata.def @tv_{k} = bytes("{hexbytes(data)}")')
        parts.append(f"""func.def @tv_run_{k}() -> (i32) {{
  %c0 = index.constant 0 : offset
  %t = global.load @tv_{k} : buffer
  %n = buffer.length %t
  %r = func.call @jv_valid(%t, %c0, %n) : (buffer, offset, offset) -> (i1)
  %w = scalar.extui %r : i1 to i32
  func.return %w : i32
}}
check.case @valid_{k} {{
  %actual = func.call @tv_run_{k}() : () -> (i32)
  %expected = check.literal value({int(strict_accepts(data))}) : i32
  check.expect.equal actual(%actual) expected(%expected) : i32
  check.return
}}""")
    for k, data in enumerate(lenient_inputs):
        want = lenient_call(data)
        parts.append(f'global.rodata.def @tl_{k} = bytes("{hexbytes(data)}")')
        parts.append(f'global.rodata.def @tl_want_{k} = bytes("{hexbytes(want)}")')
        parts.append(f"""func.def @tl_run_{k}() -> (i32) {{
  %c0 = index.constant 0 : offset
  %c64 = index.constant 128 : offset
  %true = scalar.constant true : i1
  %t = global.load @tl_{k} : buffer
  %want = global.load @tl_want_{k} : buffer
  %n = buffer.length %t
  %twice = index.add %n, %n : offset
  %quad = index.add %twice, %twice : offset
  %capacity = index.add %quad, %c64 : offset
  %out = buffer.alloca<private> align(1) %capacity : buffer
  %used = func.call @ink_lenient_call(%t, %c0, %n, %out, %c0, %true) : (buffer, offset, offset, buffer, offset, i1) -> (offset)
  %got = func.call @slice(%out, %c0, %used) : (buffer, offset, offset) -> (buffer)
  %same = func.call @equal(%got, %want) : (buffer, buffer) -> (i1)
  %w = scalar.extui %same : i1 to i32
  func.return %w : i32
}}
check.case @lenient_{k} {{
  %actual = func.call @tl_run_{k}() : () -> (i32)
  %expected = check.literal value(1) : i32
  check.expect.equal actual(%actual) expected(%expected) : i32
  check.return
}}""")
    return "\n\n".join(parts) + "\n"


def main():
    global SOURCE
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--loom-test", default=shutil.which("loom-test") or "loom-test")
    p.add_argument("--fuzz", type=int, default=400)
    p.add_argument("--keep", help="directory to keep the generated module in")
    args = p.parse_args()
    SOURCE = CONTROL.read_text()
    defs = definitions(SOURCE)
    inputs = list(dict.fromkeys(BASES + CASES + fuzz(args.fuzz)))
    # Property: the validator's language is inside the runtime parser's.
    unsafe = [d for d in inputs if strict_accepts(d) and iree_accepts(d) is False]
    if unsafe:
        raise SystemExit(f"strict_accepts() passes {len(unsafe)} inputs the runtime rejects, e.g. {unsafe[0]!r}")
    accepted = sum(strict_accepts(d) for d in inputs)
    lenient_inputs = [d for d in inputs if not strict_accepts(d)]
    print(f"{len(inputs)} inputs: {accepted} valid, {len(lenient_inputs)} malformed; "
          f"{sum(iree_accepts(d) is True and not strict_accepts(d) for d in inputs)} the runtime accepts but the "
          f"validator sends to the lenient path (comments, byte-order mark)")
    module = build_module(defs, inputs, lenient_inputs)
    work = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix="toolcall-check-"))
    work.mkdir(parents=True, exist_ok=True)
    path = work / "toolcall_check.loom"
    path.write_text(module)
    run = subprocess.run([args.loom_test, str(path)], capture_output=True, text=True)
    try:
        report = json.loads(run.stdout)
    except json.JSONDecodeError:
        print(run.stdout[-3000:], run.stderr[-3000:], sep="\n")
        raise SystemExit(f"loom-test did not produce a report (exit {run.returncode}); module: {path}")
    failed = [s for s in report.get("samples", []) if not s.get("passed")]
    issues = report.get("planning_issues", [])
    for s in failed[:10]:
        name = s.get("case", "")
        k = int(name.rsplit("_", 1)[1]) if name.rsplit("_", 1)[-1].isdigit() else None
        source = inputs if "valid_" in name else lenient_inputs
        print("FAIL", name, repr(source[k])[:160] if k is not None and k < len(source) else "", s.get("issues", ""))
    for issue in issues[:5]:
        print("PLANNING", issue)
    total = len(report.get("samples", []))
    print(f"loom-test: {total - len(failed)}/{total} cases passed, {len(issues)} planning issues")
    if failed or issues or total != len(inputs) + len(lenient_inputs) + len(PARSE_CASES):
        raise SystemExit(1)
    if not args.keep:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()

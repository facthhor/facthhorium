"""GPU A/B for the UD-IQ4_XS dead-row skip: the same prompts, greedy, on two package roots that differ only in
program/llm-xs-q8-df2.loom (before / after tools/dflash2_fast.py learned the XS coda kernels).

    python3 -B tests/xs_deadrow_ab.py --old ROOT_BEFORE --new ROOT_AFTER [--out DIR] [--long 32768,90000]

Checks: every reply is identical between the two (dead rows are never read, so skipping them must not change a
token), and decode speed per prompt from the relay's own timing lines. One engine at a time on --port, each with
its own FACTHHORIUM_LOG_DIR. It refuses to start while llama-swap (localhost:8080/running) has a model loaded or
the GPU holds more than 3 GiB, and it stops its engine at once if llama-swap starts loading one (an interactive
client always wins) or MemAvailable falls under 1.75 GiB.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
MODEL = 'xs-deadrow-ab'
CHARS_PER_TOKEN = 3.4
SHORT = [
    "Explain how a hash map handles collisions, with a short example.",
    "Write a short story (about 200 words) about a robot learning to paint.",
    "Write a Python function that merges overlapping intervals, with a docstring and two tests.",
    "Explain why the square root of 2 is irrational.",
    "Describe how TCP's three-way handshake works.",
    "Design a simple REST API for a todo-list app: endpoints, methods and payloads.",
]


def meminfo():
    vals = {}
    for line in open('/proc/meminfo'):
        k, v = line.split(':', 1)
        vals[k] = int(v.split()[0]) * 1024
    gtt = 0
    for card in Path('/sys/class/drm').glob('card*/device/mem_info_gtt_used'):
        gtt = max(gtt, int(card.read_text()))
    return vals['MemAvailable'], gtt


def swap_running():
    try:
        with urllib.request.urlopen('http://127.0.0.1:8080/running', timeout=2) as r:
            return json.load(r).get('running', [])
    except Exception:
        return []


def haystack(tokens):
    """Repository text (no repeats) up to about `tokens` tokens, file by file."""
    files = sorted(HERE.glob('tools/*.py')) + [HERE / 'server.py'] + sorted(HERE.glob('tests/*.py')) + \
        [HERE / 'MODIFICATIONS.md', HERE / 'README.md']
    want, parts, size = int(tokens * CHARS_PER_TOKEN), [], 0
    for f in files:
        text = f'# ===== file: {f.relative_to(HERE)} =====\n{f.read_text()}\n'
        if size + len(text) > want:
            text = text[:want - size]
        parts.append(text)
        size += len(text)
        if size >= want:
            break
    return ''.join(parts)


def plan(long_sizes):
    for i, p in enumerate(SHORT):
        yield f'short/{i}', p
    for n in long_sizes:
        ctx = haystack(n)
        last = re.findall(r'^# ===== file: (\S+) =====$', ctx, re.M)[-1]
        yield f'long/{n}/explain', ctx + (f'\n\nIn about 200 words, explain what the last file above ({last}) does '
                                         'and how its main parts fit together.')
        names = re.findall(r'^def (\w+)\(', ctx, re.M)
        name = names[len(names) // 2]
        yield f'long/{n}/edit', ctx + (f'\n\nReproduce the function `{name}` from above exactly, but add type hints '
                                      'to its signature. Reply with only the code.')


def chat(port, prompt, max_tokens):
    body = dict(model=MODEL, messages=[dict(role='user', content=prompt)], max_tokens=max_tokens, stream=True,
                stream_options=dict(include_usage=True), temperature=0,
                chat_template_kwargs=dict(enable_thinking=True, reasoning_effort='high'))
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    out = dict(content='', reasoning='', usage={}, error=None)
    t0 = time.time()
    first = last = None
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw in resp:
                if not raw.startswith(b'data:'):
                    continue
                data = raw[5:].strip()
                if data == b'[DONE]':
                    break
                ev = json.loads(data)
                if 'error' in ev:
                    out['error'] = str(ev['error'])[:500]
                out['usage'] = ev.get('usage') or out['usage']
                for ch in ev.get('choices', []):
                    d = ch.get('delta', {})
                    got = False
                    for k, dst in (('content', 'content'), ('reasoning_content', 'reasoning')):
                        if d.get(k):
                            out[dst] += d[k]
                            got = True
                    if got:
                        last = time.time()
                        first = first or last
    except Exception as e:
        out['error'] = f'{type(e).__name__}: {e}'
    out['wall_s'] = time.time() - t0
    out['ttft_s'] = (first - t0) if first else None
    gen = (out['usage'] or {}).get('completion_tokens', 0)
    out['client_tps'] = (gen - 1) / (last - first) if first and last and last > first and gen > 1 else None
    return out


def relay_timings(log):
    """task -> (prompt tokens, prompt ms, gen tokens, gen ms) from the relay's llama.cpp-style lines."""
    rows, cur = [], {}
    if not log.is_file():
        return rows
    for line in log.read_text(errors='replace').splitlines():
        m = re.search(r'\| task (\d+) \| +(prompt eval time|eval time) = ([\d.]+) ms / (\d+) tokens', line)
        if m:
            cur.setdefault(int(m.group(1)), {})[m.group(2)] = (int(m.group(4)), float(m.group(3)))
        m = re.search(r'\| task (\d+) \| stop processing: n_tokens = (\d+)', line)
        if m and int(m.group(1)) in cur:
            t = cur.pop(int(m.group(1)))
            rows.append(dict(ctx=int(m.group(2)), prompt=t.get('prompt eval time'), gen=t.get('eval time')))
    return rows


class Engine:
    def __init__(self, root, port, logdir):
        self.root, self.port, self.logdir = root, port, logdir
        self.proc, self.why, self.stop = None, [], threading.Event()

    def __enter__(self):
        if swap_running():
            raise SystemExit('llama-swap has a model loaded (localhost:8080/running): not starting a second engine')
        avail, gtt = meminfo()
        if gtt > 3 * 2**30:
            raise SystemExit(f'GPU already holds {gtt / 2**30:.1f} GiB: not starting')
        self.logdir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', RATI0_LOOM_LIGHT='1', RATI0_LOOM_MODEL_ID=MODEL,
                   FACTHHORIUM_PRESET='xs-q8', FACTHHORIUM_LORA='parameter/Inkling-2-Mini-pi-adapted-lora-F16.gguf',
                   FACTHHORIUM_LOG_DIR=str(self.logdir), PATH=str(self.root / 'runtime') + ':' + os.environ['PATH'])
        with (self.logdir / 'server.out').open('a') as f:
            self.proc = subprocess.Popen([sys.executable, '-B', str(self.root / 'server.py'), str(self.port)],
                                         cwd=self.root, env=env, stdout=f, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        threading.Thread(target=self.watch, daemon=True).start()
        for _ in range(420):
            if self.proc.poll() is not None or self.why:
                raise RuntimeError(f'engine stopped at startup ({self.proc.returncode}): {self.why}')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/v1/models', timeout=1) as r:
                    if MODEL in [m['id'] for m in json.load(r)['data']]:
                        return self
            except OSError:
                pass
            time.sleep(1)
        raise RuntimeError('engine startup timeout')

    def watch(self):
        with (self.logdir / 'memory.jsonl').open('a', buffering=1) as f:
            while not self.stop.is_set():
                avail, gtt = meminfo()
                print(json.dumps(dict(t=time.time(), avail=avail, gtt=gtt)), file=f)
                why = None
                if swap_running():
                    why = 'llama-swap started loading a model: stopped the test engine so rati0 can have the GPU'
                elif avail < 1.75 * 2**30:
                    why = f'MemAvailable {avail / 2**30:.2f} GiB under 1.75 GiB'
                if why:
                    self.why.append(why)
                    self.kill()
                    return
                self.stop.wait(0.25)

    def kill(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def __exit__(self, *exc):
        self.stop.set()
        self.kill()
        for _ in range(60):  # wait for the GPU memory to come back before the next engine
            if meminfo()[1] < 3 * 2**30:
                break
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--old', type=Path, required=True)
    ap.add_argument('--new', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=HERE / 'logs' / f'xs-deadrow-ab-{time.strftime("%Y%m%d-%H%M")}')
    ap.add_argument('--port', type=int, default=18324)
    ap.add_argument('--long', default='32768,90000')
    ap.add_argument('--max-tokens', type=int, default=512)
    a = ap.parse_args()
    a.out = a.out.resolve()
    sizes = [int(x) for x in a.long.split(',') if x]
    prompts = list(plan(sizes))
    a.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for variant, root in (('old', a.old), ('new', a.new)):
        print(f'[{time.strftime("%H:%M:%S")}] {variant}: starting {root}', flush=True)
        recs = results[variant] = []
        with Engine(root.resolve(), a.port, a.out / variant) as eng:
            chat(a.port, 'Say hello.', 32)  # warm-up, not compared
            for key, prompt in prompts:
                if eng.why:
                    raise SystemExit(f'{variant}: aborted: {eng.why}')
                r = chat(a.port, prompt, a.max_tokens)
                r['key'] = key
                recs.append(r)
                u = r['usage'] or {}
                print(f'[{time.strftime("%H:%M:%S")}] {variant} {key}: prompt {u.get("prompt_tokens")} gen '
                      f'{u.get("completion_tokens")} client {r["client_tps"] or 0:.1f} tok/s'
                      f'{" ERROR " + r["error"] if r["error"] else ""}', flush=True)
            if eng.why:
                raise SystemExit(f'{variant}: aborted: {eng.why}')
        timings = relay_timings(a.out / variant / 'llama-server.log')[1:]  # [0] = warm-up
        for r, t in zip(recs, timings):
            r['relay'] = t
        (a.out / f'{variant}.json').write_text(json.dumps(recs, indent=1))
    lines = [f'{"prompt":22} {"ctx":>7} {"gen":>5} {"old tok/s":>10} {"new tok/s":>10} {"change":>8}  same reply']
    same_all, tot = True, {'old': [0, 0.0], 'new': [0, 0.0]}
    for o, n in zip(results['old'], results['new']):
        same = (o['content'], o['reasoning']) == (n['content'], n['reasoning']) and not o['error'] and not n['error']
        same_all &= same
        tps = {}
        for v, r in (('old', o), ('new', n)):
            g = (r.get('relay') or {}).get('gen')
            tps[v] = g[0] * 1000 / g[1] if g and g[1] > 0 else (r['client_tps'] or float('nan'))
            if g:
                tot[v][0] += g[0]
                tot[v][1] += g[1]
        ctx = (o['usage'] or {}).get('prompt_tokens', 0)
        gen = (o['usage'] or {}).get('completion_tokens', 0)
        lines.append(f'{o["key"]:22} {ctx:>7} {gen:>5} {tps["old"]:>10.1f} {tps["new"]:>10.1f} '
                     f'{(tps["new"] / tps["old"] - 1) * 100:>+7.1f}%  {"yes" if same else "NO"}')
    agg = {v: (t[0] * 1000 / t[1] if t[1] else float('nan')) for v, t in tot.items()}
    lines.append(f'{"all tokens":22} {"":>7} {"":>5} {agg["old"]:>10.1f} {agg["new"]:>10.1f} '
                 f'{(agg["new"] / agg["old"] - 1) * 100:>+7.1f}%  {"ALL SAME" if same_all else "DIFFERENCES"}')
    report = '\n'.join(lines)
    (a.out / 'summary.txt').write_text(report + '\n')
    print(report)
    sys.exit(0 if same_all else 1)


if __name__ == '__main__':
    main()

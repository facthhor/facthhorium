"""DFlash2 confidence-cut cap A/B on long prose and copy (V05-BOARD P1 #1).

theta(pos) = min(0.45 + 0.2 * pos / 65536, CAP) is at CAP from ~115K tokens. Each variant root is a copy of this
worktree whose xs-q8 DFlash2 program differs only in CAP (one constant). Every variant runs the same greedy
prompts at long context; verification is lossless, so replies must be identical and only speed may change.
Per request it reports decode tok/s (relay timing lines) and tokens per verify step (Loom's counters, read at the
first streamed token and at the end, so prefill epochs are excluded).

  python tests/theta_cap_ab.py --prose-dir DIR_OF_MARKDOWN --caps 0.8,0.7,0.6 --sizes 110000,200000 --out OUT

Same GPU rules as xs_deadrow_ab.py: refuses while llama-swap has a model, yields at once if it loads one.
"""
import argparse
import json
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xs_deadrow_ab as t  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
PORT = 18324
CAP_LINE = '%lv_tmax = scalar.constant 8.000000e-01 : f32'
PROGRAM = 'program/llm-xs-q8-df2.loom'
CHARS_PER_TOKEN = 3.6  # markdown prose; the relay reports the real count


def variant_root(cap, roots):
    if abs(cap - 0.8) < 1e-9:
        return HERE
    dst = roots / f'cap{round(cap * 100):02d}'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(HERE, dst, symlinks=True, ignore=shutil.ignore_patterns('logs', '.git', '__pycache__'))
    src = (HERE / PROGRAM).read_text()
    assert src.count(CAP_LINE) == 1, 'expected exactly one theta cap constant'
    (dst / PROGRAM).write_text(src.replace(CAP_LINE, f'%lv_tmax = scalar.constant {cap:.6e} : f32'))
    return dst


def prose(prose_dir, tokens):
    want, parts, size = int(tokens * CHARS_PER_TOKEN), [], 0
    for f in sorted(Path(prose_dir).rglob('*.md')):
        text = f'\n\n<!-- file: {f.relative_to(prose_dir)} -->\n\n{f.read_text(errors="replace")}'
        parts.append(text[:want - size])
        size += len(parts[-1])
        if size >= want:
            break
    return ''.join(parts)


def plan(prose_dir, sizes):
    for n in sizes:
        ctx = prose(prose_dir, n)
        paras = [p for p in re.split(r'\n\s*\n', ctx[len(ctx) * 3 // 5:])
                 if 400 <= len(p) <= 900 and p[:1].isalpha() and '```' not in p and '|' not in p]
        start = ' '.join(paras[0].split()[:10])
        yield f'{n}/explain', ctx + ('\n\nIn about 250 words, explain in your own words how the documentation above '
                                     'says a served model keeps and reuses conversation state between requests.')
        yield f'{n}/essay', ctx + ('\n\nSet the documentation aside. Write an essay of about 300 words on why people '
                                   'keep gardens. Plain prose, no headings.')
        yield f'{n}/copy', ctx + (f'\n\nQuote, word for word and with no changes, the paragraph above that begins '
                                  f'"{start}". Reply with only that paragraph.')


def counters():
    with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/metrics', timeout=3) as r:
        text = r.read().decode()
    out = {}
    for f in ('draft_proposed_tokens', 'draft_accepted_inputs', 'completed_epochs', 'decode_tokens'):
        m = re.search(rf'loom_serve_model_observation(?:_total)?\{{[^}}]*field="{f}"[^}}]*\}} (\d+)', text)
        out[f] = int(m.group(1)) if m else None
    return out


def chat(prompt, max_tokens):
    """xs_deadrow_ab.chat, plus Loom's counters at the first streamed token and at the end."""
    body = dict(model=t.MODEL, messages=[dict(role='user', content=prompt)], max_tokens=max_tokens, stream=True,
                stream_options=dict(include_usage=True), temperature=0,
                chat_template_kwargs=dict(enable_thinking=True, reasoning_effort='high'))
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    out = dict(content='', reasoning='', usage={}, error=None, at_first=None, at_end=None)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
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
                    for k, dst in (('content', 'content'), ('reasoning_content', 'reasoning')):
                        if d.get(k):
                            out[dst] += d[k]
                            if out['at_first'] is None:
                                out['ttft_s'] = time.time() - t0
                                out['at_first'] = counters()
    except Exception as e:
        out['error'] = f'{type(e).__name__}: {e}'
    out['at_end'] = counters()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prose-dir', type=Path, required=True)
    ap.add_argument('--caps', default='0.8,0.7,0.6')
    ap.add_argument('--sizes', default='110000,200000')
    ap.add_argument('--max-tokens', type=int, default=512)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    caps = [float(x) for x in a.caps.split(',')]
    prompts = list(plan(a.prose_dir, [int(x) for x in a.sizes.split(',')]))
    roots = HERE.parent / 'facthhorium-v05-caps'
    res = {}
    for cap in caps:
        root = variant_root(cap, roots)
        name = f'cap{round(cap * 100):02d}'
        print(f'[{time.strftime("%H:%M:%S")}] {name}: starting {root}', flush=True)
        recs = res[name] = []
        with t.Engine(root, PORT, a.out / name) as eng:
            t.chat(PORT, 'Say hello.', 32)
            for key, p in prompts:
                if eng.why:
                    raise SystemExit(f'{name}: aborted: {eng.why}')
                r = chat(p, a.max_tokens)
                r['key'] = key
                recs.append(r)
                f, e = r['at_first'] or {}, r['at_end'] or {}
                steps = (e.get('completed_epochs') or 0) - (f.get('completed_epochs') or 0)
                toks = (e.get('decode_tokens') or 0) - (f.get('decode_tokens') or 0)
                prop = (e.get('draft_proposed_tokens') or 0) - (f.get('draft_proposed_tokens') or 0)
                acc = (e.get('draft_accepted_inputs') or 0) - (f.get('draft_accepted_inputs') or 0)
                r['steps'], r['step_tokens'], r['proposed'], r['accepted'] = steps, toks, prop, acc
                print(f'[{time.strftime("%H:%M:%S")}] {name} {key}: prompt {r["usage"].get("prompt_tokens")} '
                      f'gen {r["usage"].get("completion_tokens")} ttft {r.get("ttft_s") or 0:.0f}s '
                      f'tok/step {toks / steps if steps else 0:.2f} accepted {acc}/{prop}'
                      f'{" ERROR " + r["error"] if r["error"] else ""}', flush=True)
        for r, x in zip(recs, t.relay_timings(a.out / name / 'llama-server.log')[1:]):
            r['relay'] = x
        (a.out / f'{name}.json').write_text(json.dumps(recs, indent=1))
    names = list(res)
    base = {r['key']: r for r in res[names[0]]}
    lines = [f"{'prompt':16} {'ctx':>7} " + ' '.join(f'{n:>15}' for n in names) + '  same as ' + names[0]]
    for key, _ in prompts:
        row, same = [], []
        for n in names:
            r = [x for x in res[n] if x['key'] == key][0]
            g = (r.get('relay') or {}).get('gen')
            tps = g[0] * 1000 / g[1] if g else float('nan')
            tps_step = r['step_tokens'] / r['steps'] if r['steps'] else float('nan')
            row.append(f'{tps:6.1f} t/s {tps_step:4.2f}')
            same.append((r['reasoning'], r['content']) == (base[key]['reasoning'], base[key]['content']))
        ctx = base[key]['usage'].get('prompt_tokens')
        lines.append(f'{key:16} {ctx:>7} ' + ' '.join(f'{x:>15}' for x in row) + '  ' +
                     ' '.join('yes' if s else 'NO' for s in same[1:]))
    lines.append('(each cell: decode tok/s from the relay log, tokens per verify step from Loom counters)')
    (a.out / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()

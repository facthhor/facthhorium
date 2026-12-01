#!/usr/bin/env python3
"""Generate the DFlash2 program files of the km-q8 and xs-q8 presets from this package's DSpark programs.

    python3 tools/dflash2_build.py [--check]

For each target (km, xs) it stages a single-preset copy of the Q8 programs in a temporary directory, runs
tools/dflash2.py (the DFlash2 drafter: 5-layer block-diffusion draft model, 7 drafts per step) and
tools/dflash2_fast.py with the settings this release tested, then copies the results into the package:

    program/llm-km-q8-df2.loom, program/llm-xs-q8-df2.loom      target + drafter kernels and commands
    program/prepare-df2.loom, program/prepare-xs-df2.loom       weight preparation (+ the drafter's policies)
    program/prepare-xs-df2-lora.loom                            the same for XS with FACTHHORIUM_LORA
    program/control-df2.loom, program/storage-q8-df2.loom       4-row verify stage, drafter K/V carry
    df2_weights.loom, df2_warm_weights.loom                     the drafter's weight policies

dflash2_fast.py settings: confidence cut with threshold min(0.45 + 0.2 * position / 65536, 0.8) (the cap keeps
drafts alive past ~180K tokens), compiled 4-row verify/propose stages from position 16384, and the far-key
attention kernels of tools/far_attn2.py in the global layers' verify. --check regenerates into a temporary
directory and compares with the files in the package instead of writing.
"""
import argparse
import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
DRAFT_NAME = 'Inkling-2-Mini-DFlash2-Draft-BF16.gguf'
FAST = ['--theta-a', '0.45', '--theta-b', '0.2', '--theta-max', '0.8', '--stage4-from', '16384', '--far2']
SHARED = ('control.loom', 'service.loom', 'vision_prepare.loom', 'vision_control.loom', 'vision_stages.loom',
          'vision_encoder.loom')
POLICY_XS = 'global.rodata.def @policy = bytes("' + b'weights-xs.loom'.hex() + '")'
POLICY_KM = 'global.rodata.def @policy = bytes("' + b'weights.loom'.hex() + '")'


def stage(target, base, draft):
    """A single-preset package ("chat" preset, "gguf" variant, "source" programs) as dflash2.py expects."""
    import json
    (base / 'program').mkdir(parents=True)
    for f in SHARED:
        shutil.copy2(ROOT / 'program' / f, base / 'program' / f)
    shutil.copy2(ROOT / f'program/llm-{target}-q8.loom', base / 'program/llm.loom')
    shutil.copy2(ROOT / 'program/storage-q8.loom', base / 'program/storage.loom')
    shutil.copy2(ROOT / ('program/prepare-xs.loom' if target == 'xs' else 'program/prepare.loom'),
                 base / 'program/prepare.loom')
    # head_weights.loom is also dflash2.py's template for the drafter's policy, so it is the K_M one for both.
    for f in ('weights.loom', 'head_weights.loom', 'llm_config.json', 'server.py'):
        shutil.copy2(ROOT / f, base / f)
    (base / 'parameter').mkdir()
    data = ['weights-xs.loom', 'head_weights-xs.loom'] if target == 'xs' else ['weights.loom', 'head_weights.loom']
    card = {'model': {'id': 'stage'},
            'programs': {'source': {'inputs': [{'path': 'program/prepare.loom', 'data': data + ['llm_config.json']}],
                                    'libraries': ['program/llm.loom']}},
            'variants': {'gguf': {'services': {'chat': {'parameters': {'draft': {'files': []}}}}}},
            'presets': {'chat': {'execution': {'draft_depth': 3}}}}
    (base / 'facthhorium.json').write_text(json.dumps(card))


def build(out):
    draft = ROOT / 'parameter' / DRAFT_NAME
    if not draft.is_file():   # dflash2.py only links it; any file of that name does for generating programs
        draft = out / DRAFT_NAME
        draft.write_bytes(b'')
    results = {}
    for target in ('km', 'xs'):
        base, mid, fast = out / f'base-{target}', out / f'df2-{target}', out / f'fast-{target}'
        stage(target, base, draft)
        subprocess.run([sys.executable, str(TOOLS / 'dflash2.py'), str(base), str(mid), str(draft)], check=True)
        subprocess.run([sys.executable, str(TOOLS / 'dflash2_fast.py'), str(mid), str(fast)] + FAST, check=True)
        results[target] = fast
    km, xs = results['km'], results['xs']
    for f in ('program/control.loom', 'program/storage.loom', 'df2_weights.loom', 'df2_warm_weights.loom'):
        if not filecmp.cmp(km / f, xs / f, shallow=False):
            raise SystemExit(f'{f} differs between the km and xs builds')
    prep_xs = (xs / 'program/prepare.loom').read_text()
    if prep_xs.count(POLICY_XS) != 1:
        raise SystemExit('program/prepare-xs.loom: expected one @policy naming weights-xs.loom')
    files = {
        'program/llm-km-q8-df2.loom': (km / 'program/llm.loom').read_text(),
        'program/llm-xs-q8-df2.loom': (xs / 'program/llm.loom').read_text(),
        'program/prepare-df2.loom': (km / 'program/prepare.loom').read_text(),
        'program/prepare-xs-df2.loom': prep_xs,
        'program/prepare-xs-df2-lora.loom': prep_xs.replace(POLICY_XS, POLICY_KM),
        'program/control-df2.loom': (km / 'program/control.loom').read_text(),
        'program/storage-q8-df2.loom': (km / 'program/storage.loom').read_text(),
        'df2_weights.loom': (km / 'df2_weights.loom').read_text(),
        'df2_warm_weights.loom': (km / 'df2_warm_weights.loom').read_text(),
    }
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--check', action='store_true', help='compare with the package instead of writing')
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        files = build(Path(tmp))
    bad = 0
    for rel, text in files.items():
        path = ROOT / rel
        if a.check:
            same = path.is_file() and path.read_text() == text
            bad += not same
            print(f"{'same' if same else 'DIFFERS'} {rel}")
        else:
            path.write_text(text)
            print(f'wrote {rel}')
    if bad:
        raise SystemExit(f'{bad} file(s) differ')


if __name__ == '__main__':
    main()

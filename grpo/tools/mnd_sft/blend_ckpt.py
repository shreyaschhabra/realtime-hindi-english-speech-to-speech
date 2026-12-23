"""Weight interpolation (WiSE-FT): out = (1 - a) * base + a * tuned, tensor by tensor, computed in fp32, saved as bf16.

    python -m tools.mnd_sft.blend_ckpt --base base/model.safetensors --tuned tuned/model.safetensors --alpha 0.5 --out OUTDIR

OUTDIR gets model.safetensors (same 408 keys and dtypes as the inputs) and blend.json (alpha, input sha256s). Needs about
13 GB of RAM and 6.3 GB of disk. Refuses if the key sets or shapes differ. The result is still 'this checkpoint with weights
we fine-tuned' for the PS (a weighted average of the base and our run); report it as such.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def base_tensor(fb, key, tuned_keys):
    """The base tensor in the TUNED file's layout. Some tuned files store each attention projection as in_projs.N / out_projs.N
    (one tensor per slice) where the base stores one packed in_proj_weight / out_proj.weight; the base tensor is then cut into
    equal parts along dim 0 in the order of the slice index."""
    if key in fb.keys():
        return fb.get_tensor(key)
    m = re.match(r'(.*)\.(in|out)_projs\.(\d+)\.weight$', key)
    if not m:
        raise ValueError(f'no base tensor for {key}')
    prefix, kind, idx = m.group(1), m.group(2), int(m.group(3))
    packed = fb.get_tensor(f'{prefix}.{kind}_proj_weight' if kind == 'in' else f'{prefix}.out_proj.weight')
    n = sum(1 for k in tuned_keys if re.match(re.escape(prefix) + rf'\.{kind}_projs\.\d+\.weight$', k))
    if packed.shape[0] % n:
        raise ValueError(f'cannot split {prefix} {kind} into {n}')
    return packed.chunk(n, 0)[idx]


def blend(fb, ft, alpha):
    keys = sorted(ft.keys())
    covered = set()
    out = {}
    for k in keys:
        t = ft.get_tensor(k)
        b = base_tensor(fb, k, keys)
        if b.shape != t.shape or b.dtype != t.dtype:
            raise ValueError(f'shape or dtype differs for {k}: {tuple(b.shape)} vs {tuple(t.shape)}')
        out[k] = ((1 - alpha) * b.float() + alpha * t.float()).to(b.dtype) if b.is_floating_point() else t
        m = re.match(r'(.*)\.(in|out)_projs\.\d+\.weight$', k)
        covered.add(k if not m else (f'{m.group(1)}.in_proj_weight' if m.group(2) == 'in' else f'{m.group(1)}.out_proj.weight'))
    missing = set(fb.keys()) - covered
    if missing:
        raise ValueError(f'{len(missing)} base tensors are not covered by the tuned file, e.g. {sorted(missing)[:3]}')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--tuned', type=Path, required=True)
    p.add_argument('--alpha', type=float, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if not 0. <= a.alpha <= 1.:
        raise ValueError('alpha must be in [0, 1]')
    a.out.mkdir(parents=True, exist_ok=True)
    out = {}
    with safe_open(str(a.base), 'pt') as fb, safe_open(str(a.tuned), 'pt') as ft:
        out = blend(fb, ft, a.alpha)
    save_file(out, str(a.out / 'model.safetensors'), metadata={'format': 'pt'})
    (a.out / 'blend.json').write_text(json.dumps({'alpha': a.alpha, 'base': str(a.base), 'base_sha256': sha(a.base),
                                                 'tuned': str(a.tuned), 'tuned_sha256': sha(a.tuned), 'keys': len(out)}, indent=1) + '\n')
    print(json.dumps({'alpha': a.alpha, 'keys': len(out)}))


if __name__ == '__main__':
    main()

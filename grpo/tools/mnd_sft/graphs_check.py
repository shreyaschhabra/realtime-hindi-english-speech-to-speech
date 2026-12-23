"""Does decoding with CUDA graphs give the same tokens as eager decoding, and how much faster is it?

Greedy PAD-2 on the first --clips dev-real clips (base model), once eager and once with graphs, through
grpo_train.sample_group (group 1 and group --group). Reports per clip: identical text tokens, seconds.
Sampled decoding is compared too (same seed): it may legitimately differ if kernels differ, so only the
greedy result decides.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from .decode_quality import validate_inputs
from .grpo_train import sample_group
from .runtime import load, user_codes


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ('root', 'ids', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--references', type=Path, nargs=2, required=True)
    p.add_argument('--clips', type=int, default=4)
    p.add_argument('--group', type=int, default=4)
    a = p.parse_args()
    ids, _, manifest, _ = validate_inputs(a.root, a.ids, a.references)
    ci, mimi, lm, tok, conditions = load(a.root, 'cuda')
    from moshi.run_inference import get_condition_tensors
    group_conditions = get_condition_tensors(ci.model_type, lm, batch_size=a.group, cfg_coef=1)
    pad, warm = tok.pad_id(), max(lm.delays)
    rows = []
    for clip in ids[:a.clips]:
        entry = manifest[clip]
        user = user_codes(mimi, a.root / 'data200' / entry['audio'], math.ceil((entry['duration'] + 10) * 12.5), warm, lm.device)
        row = {'clip_id': clip, 'frames': user.shape[-1]}
        greedy = {}
        for eager in (True, False):
            for g, cond in ((1, conditions), (a.group, group_conditions)):
                torch.cuda.synchronize()
                t0 = time.time()
                tokens, codes = sample_group(lm, ci, cond, user, pad, g, temp=1., temp_text=1., top_k=1, top_k_text=1,
                                             greedy=True, eager=eager)
                torch.cuda.synchronize()
                key = ('eager' if eager else 'graphs') + f'_g{g}'
                row[key + '_s'] = round(time.time() - t0, 1)
                greedy[key] = tokens
        row['greedy_same_g1'] = torch.equal(greedy['eager_g1'], greedy['graphs_g1'])
        row['greedy_same_batched'] = torch.equal(greedy['eager_g%d' % a.group], greedy['graphs_g%d' % a.group])
        row['batch_rows_equal_single'] = all(torch.equal(greedy['graphs_g%d' % a.group][i], greedy['graphs_g1'][0])
                                             for i in range(a.group))
        for eager in (True, False):
            torch.manual_seed(1773)
            tokens, _ = sample_group(lm, ci, group_conditions, user, pad, a.group, temp=.8, temp_text=.7, top_k=250,
                                     top_k_text=25, eager=eager)
            greedy['sampled_' + ('eager' if eager else 'graphs')] = tokens
        row['sampled_same'] = torch.equal(greedy['sampled_eager'], greedy['sampled_graphs'])
        rows.append(row)
        print(json.dumps(row), flush=True)
    a.out.write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()

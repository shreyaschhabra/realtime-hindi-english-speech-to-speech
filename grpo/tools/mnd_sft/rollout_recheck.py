"""Does the reward that picks the best of 8 rollouts (Luna chrF) agree with an independent meaning judge?

    python -m tools.mnd_sft.rollout_recheck --rollouts rollouts_24x8.json --out recheck.json \\
        [--judge-url http://127.0.0.1:8100 --model gemma-4-31B-it-qat-w4a16-ct --sw-reward sw_reward.py]
    python -m tools.mnd_sft.rollout_recheck --rollouts rollouts_24x8.json --out recheck.json --items-only   # no judge, no GPU

Input: Ajitesh's grpo_pilot_24/rollouts_24x8.json (configs -> clips -> rollouts with text and chrf_luna, plus greedy_text).
Every rollout and each clip's greedy text is shown to the strict checklist judge ONE AT A TIME as a single chunk (the file has
no piece timing, so this checks meaning only, not latency), without the reference English. Also scored with no judge:
the exact spoken-digit check (digit_reward) of each text against the Hindi.
Per config the report gives, with a 10,000-resample clip bootstrap:
  rho      mean within-clip Spearman between chrF and judge q (does chrF rank rollouts like the judge?)
  pick     judge q of the rollout with the best chrF minus judge q of greedy (does the chrF-picked winner really win?)
  oracle   judge q of the judge's own best rollout minus greedy (the headroom a judge reward could use)
  rand     judge q of a random rollout minus greedy (the baseline: what sampling alone costs)
  digits   exact digit-string rate of greedy, mean rollout, chrF-picked rollout
If pick is not clearly above rand, chrF-style rewards would train toward noise; if oracle is large, a judge reward has room.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import digit_reward as D


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    ra, rb = a.argsort().argsort().astype(float), b.argsort().argsort().astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def boot(x, seed=1773):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(10000)]
    return {'mean': float(x.mean()), 'ci95': [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], 'n': len(x)}


def make_items(data):
    items, keys = [], []
    for cfg, c in data['configs'].items():
        for clip in c['clips']:
            words = clip['hindi'].split()
            hw = [{'w': w, 'start': 0.4 * i, 'end': 0.4 * i + 0.3} for i, w in enumerate(words)]
            cand = [('greedy', None, clip['greedy_text'])] + [('r', r['sample_idx'], r['text']) for r in clip['rollouts']]
            for kind, idx, text in cand:
                items.append({'id': f"{clip['id']}|{cfg}|{kind}{'' if idx is None else idx}", 'words': [h['w'] for h in hw],
                              'hi_times': [h['end'] for h in hw], 'ref': None,
                              'chunks': [{'en': text, 'hi_end': len(words)}]})
                keys.append((cfg, clip['id'], kind, idx))
    return items, keys


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rollouts', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--judge-url', default='http://127.0.0.1:8100')
    p.add_argument('--model', default='gemma-4-31B-it-qat-w4a16-ct')
    p.add_argument('--sw-reward', type=Path)
    p.add_argument('--items-only', action='store_true')
    p.add_argument('--workers', type=int, default=32)
    a = p.parse_args()
    data = json.loads(a.rollouts.read_text())
    items, keys = make_items(data)
    if a.items_only or not a.sw_reward:
        a.out.write_text(json.dumps({'n_items': len(items), 'items': items}, ensure_ascii=False) + '\n')
        print(len(items), 'items written (no judge run)')
        return
    from . import judge_reward as J
    sw = J.load_sw_reward(a.sw_reward)
    verdicts = J.JudgeClient(sw, a.judge_url, a.model, workers=a.workers)(items)
    scored = J.score_items(sw, items, verdicts, [True] * len(items))
    q = {k: s['q'] for k, s in zip(keys, scored)}
    dig = {}
    for cfg, c in data['configs'].items():
        for clip in c['clips']:
            for kind, idx, text in [('greedy', None, clip['greedy_text'])] + [('r', r['sample_idx'], r['text']) for r in clip['rollouts']]:
                s = D.score(clip['hindi'].split(), text)
                dig[(cfg, clip['id'], kind, idx)] = s
    report = {'judge': {'url': a.judge_url, 'model': a.model}, 'unparsed': sum(v is None for v in q.values()), 'configs': {},
              'per_rollout': [{'config': k[0], 'id': k[1], 'kind': k[2], 'sample_idx': k[3], 'q': v} for k, v in q.items()]}
    for cfg, c in data['configs'].items():
        rho, pick, orac, rand, dg, dr, dp = [], [], [], [], [], [], []
        rng = np.random.default_rng(7)
        for clip in c['clips']:
            g = q[(cfg, clip['id'], 'greedy', None)]
            rs = [(r['sample_idx'], r['chrf_luna'], q[(cfg, clip['id'], 'r', r['sample_idx'])]) for r in clip['rollouts']]
            if g is None or any(x[2] is None for x in rs):
                continue
            rho_c = spearman([x[1] for x in rs], [x[2] for x in rs])
            if rho_c is not None:
                rho.append(rho_c)
            best = max(rs, key=lambda x: x[1])
            pick.append(best[2] - g)
            orac.append(max(x[2] for x in rs) - g)
            rand.append(float(np.mean([x[2] for x in rs])) - g)
            if dig[(cfg, clip['id'], 'greedy', None)] is not None:
                dg.append(dig[(cfg, clip['id'], 'greedy', None)]['exact'])
                dr.append(float(np.mean([dig[(cfg, clip['id'], 'r', x[0])]['exact'] for x in rs])))
                dp.append(dig[(cfg, clip['id'], 'r', best[0])]['exact'])
        report['configs'][cfg] = {'rho_chrf_vs_judge': boot(rho), 'pick_minus_greedy': boot(pick), 'oracle_minus_greedy': boot(orac),
                                  'random_minus_greedy': boot(rand),
                                  'digits': {'clips_with_digits': len(dg), 'greedy': float(np.mean(dg)) if dg else None,
                                             'mean_rollout': float(np.mean(dr)) if dr else None,
                                             'chrf_picked': float(np.mean(dp)) if dp else None}}
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()

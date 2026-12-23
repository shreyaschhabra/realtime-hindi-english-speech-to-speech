"""GRPO on the text stream with a LoRA adapter. RESEARCH PILOT: nothing from it goes into the
submission without a team decision (permission for own-sample training is unconfirmed).

One step: for each of --clips train clips, sample a group of --group attempts IN ONE BATCH from the
current policy (own audio codes saved). Score each attempt with reward v1 (frozen copy of grpo/reward.py
at db29bb7). Standardise rewards within the group; skip groups with no spread. Old log-probabilities
come from a training-style teacher forward on each attempt's own text and own audio (V-K1: ratio 1 at
the first inner epoch). Loss per counted frame: clipped surrogate on the sampling distribution
(temperature then top-k, support fixed from the old logits) plus beta * KL to the base model (adapter
switched off), k3 estimator on the sampled token.

Gate every --eval-every steps: greedy PAD-2 decode of the first --eval-clips dev-real clips; stop if
words fall below 0.9 of base, more than one clip loses half its words, or empty / unfinished rise above
base. Other stops: nonfinite loss, KL above --kl-stop, empty or unfinished rollouts above --fail-stop.
"""
import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import reward_v1 as R
from . import digit_reward as D
from .adapters import attach, save, LowRankWeight
from .core import temporal_inputs
from .decode_quality import validate_inputs
from .evaluate import generation_metrics
from .quality import measurements
from .replay import Eager
from .runtime import load, identities, digest, user_codes
from .safety import atomic_json, disk_guard, memory_guard
from .train import assert_locked_train

TAIL_SECONDS = 10
REWARD_SHA = '4765dcbad2b0e426'  # sha256 prefix of reward_v1.py (= grpo/reward.py at db29bb7)


@torch.no_grad()
def sample_group(lm, ci, conditions, user, pad, group, *, temp, temp_text, top_k, top_k_text, penalty=2.,
                 greedy=False, eager=True):
    """Batched decode of one clip: returns text [G, T] and own audio codes [G, dep_q, T]."""
    from moshi.models import LMGen
    import moshi.models.lm as module
    original = module.CUDAGraphed
    text, audio = [], []

    def logits_hook(logits):
        logits[..., pad] -= penalty

    try:
        if eager:
            module.CUDAGraphed = Eager
        settings = dict(ci.lm_gen_config)
        settings.update(use_sampling=not greedy, temp=temp, temp_text=temp_text, top_k=top_k,
                        top_k_text=top_k_text, cfg_coef=1, on_text_logits_hook=logits_hook,
                        on_text_hook=lambda x: text.append(x.detach().reshape(-1).clone()),
                        on_audio_hook=lambda x: audio.append(x.detach().clone()))
        gen = LMGen(lm, condition_tensors=conditions, **settings)
        batch = user.expand(group, -1, -1).contiguous()
        with gen.streaming(group):
            for s in range(batch.shape[-1]):
                gen.step(batch[..., s:s + 1])
    finally:
        module.CUDAGraphed = original
    tokens = torch.stack(text, 1)
    codes = torch.stack(audio, -1)
    if tokens.shape != (group, user.shape[-1]) or codes.shape != (group, lm.dep_q, user.shape[-1]):
        raise ValueError('rollout does not cover every step')
    return tokens, codes


def text_logits(lm, conditions, user, tokens, codes):
    """Training-style forward for one attempt: [T, V] logits aligned with tokens."""
    generated = torch.cat([tokens[None], codes], 0)[None]
    inputs = temporal_inputs(lm._get_initial_token(), lm.delays, generated, user)
    summed = lm.fuser.get_sum(conditions) if lm.fuser else None
    cross = lm.fuser.get_cross(conditions) if lm.fuser else None
    _, logits = lm.forward_text(inputs, summed, cross)
    return logits[0, 0].float()


def sampling_logq(logits, tokens, pad, penalty, temp, support):
    x = logits.clone()
    x[:, pad] = x[:, pad] - penalty
    x = (x / temp).masked_fill(~support, float('-inf'))
    return F.log_softmax(x, -1).gather(-1, tokens[:, None])[:, 0]


def support_of(logits, pad, penalty, top_k):
    x = logits.detach().clone()
    x[:, pad] -= penalty
    if not top_k or top_k >= x.shape[-1]:
        return torch.ones_like(x, dtype=torch.bool)
    return torch.zeros_like(x, dtype=torch.bool).scatter_(-1, x.topk(top_k, -1).indices, True)


@contextlib.contextmanager
def adapter_off(lm):
    layers = [m for m in lm.modules() if isinstance(m, LowRankWeight)]
    kept = [m.scale for m in layers]
    for m in layers:
        m.scale = 0.
    try:
        yield
    finally:
        for m, s in zip(layers, kept):
            m.scale = s


def words_and_times(tokens, pad, eos, piece, warm, delay):
    """Spoken words with their emission time in input seconds; whether the end token came."""
    tokens = list(tokens)
    end = tokens.index(eos) if eos in tokens else None
    words, times = [], []
    for frame, t in enumerate(tokens[:len(tokens) if end is None else end]):
        if t <= pad:
            continue
        p = piece(t)
        clock = (frame - warm - delay) / 12.5
        if p.startswith('▁') or not words:
            words.append(p.lstrip('▁'))
            times.append(clock)
        else:
            words[-1] += p
    keep = [(w, t) for w, t in zip(words, times) if w]
    return [w for w, _ in keep], [t for _, t in keep], end is not None, end


def counted(tokens, eos):
    """Frames that carry a decision: every step up to and including the first end token."""
    tokens = tokens.tolist()
    stop = tokens.index(eos) + 1 if eos in tokens else len(tokens)
    mask = torch.zeros(len(tokens), dtype=torch.bool)
    mask[:stop] = True
    return mask


def group_advantages(rewards, min_spread=0., eps=1e-6, clip=5., sd_floor=0.):
    """None (skip the group) when rewards are missing, equal, or their range is below min_spread.
    sd_floor > 0 divides by max(sd, sd_floor) (ajitesh-neon's rule), so small gaps get small weight."""
    if any(r is None or not math.isfinite(r) for r in rewards):
        return None
    r = torch.tensor(rewards, dtype=torch.float32)
    sd = r.std(unbiased=False)
    if sd < eps or float(r.max() - r.min()) < min_spread:
        return None
    return ((r - r.mean()) / max(float(sd), sd_floor)).clamp(-clip, clip)


def loss_mask(tokens, eos, warm):
    """Frames that enter the loss: from the end of the silent warm-up prefix up to and including the first end token."""
    mask = counted(tokens, eos)
    mask[:warm] = False
    return mask


def finite_terms(old, new, ref, mask):
    """Frames whose sampled token fell outside the top-k support (-inf log-prob) or went non-finite are dropped, not NaN'd.
    Returns (old, new, ref, valid mask, dropped count). bf16 batch-vs-streaming drift can put one token outside the support."""
    ok = torch.isfinite(old) & torch.isfinite(new) & torch.isfinite(ref)
    valid = mask & ok
    zero = torch.zeros_like(new)
    return (torch.where(valid, old, zero), torch.where(valid, new, zero), torch.where(valid, ref, zero), valid,
            int((mask & ~ok).sum()))


def trigram_repeat(text, times=3):
    words = text.lower().split()
    seen = {}
    for i in range(len(words) - 2):
        key = tuple(words[i:i + 3])
        seen[key] = seen.get(key, 0) + 1
    return any(v >= times for v in seen.values())


EARLY_EOS_S = 0.5   # end marker more than this before the input ended = early EOS (T-G25, from the French lab's early_eos floor)


def gate_verdict(rows, base, seed=1773):
    """Safety gate on the free-decode rows of one checkpoint against the start checkpoint. Returns (summary, failures).
    Checks: words ratio, upper words ratio (verbosity), clips losing half (only where base said something), empty and
    unfinished counts, repeated trigrams, paired chrF (clearly negative interval), and the same word ratio per corpus."""
    ids = list(rows)
    wb = sum(base[c]['word_count'] for c in ids)
    ratio = sum(rows[c]['word_count'] for c in ids) / max(1, wb)
    lost = sum(base[c]['word_count'] > 0 and rows[c]['word_count'] <= .5 * base[c]['word_count'] for c in ids)
    empty_up = sum(rows[c]['empty'] for c in ids) - sum(base[c]['empty'] for c in ids)
    noend_up = sum(rows[c]['no_end'] for c in ids) - sum(base[c]['no_end'] for c in ids)
    early = lambda r: r.get('end_minus_input_end_s') is not None and r['end_minus_input_end_s'] < -EARLY_EOS_S
    early_up = sum(early(rows[c]) for c in ids) - sum(early(base[c]) for c in ids)
    rep = sum(trigram_repeat(rows[c]['text']) for c in ids) - sum(trigram_repeat(base[c]['text']) for c in ids)
    diffs = [rows[c]['chrf'] - base[c]['chrf'] for c in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(2000)) if diffs else [0.]
    chrf_upper = means[int(.975 * (len(means) - 1))]
    summary = {'words_vs_base': round(ratio, 3), 'lost_half': lost, 'empty_up': empty_up, 'noend_up': noend_up,
               'repeat3_up': rep, 'early_eos_up': early_up, 'chrf_delta': round(sum(diffs) / max(1, len(diffs)), 2), 'chrf_delta_upper95': round(chrf_upper, 2)}
    failures = []
    if ratio < .9:
        failures.append('words below 0.9 of start')
    if ratio > 1.3:
        failures.append('words above 1.3 of start (verbosity or loops)')
    if lost > 1:
        failures.append('more than one clip lost half its words')
    if empty_up > 0 or noend_up > 0:
        failures.append('empty or unfinished above start')
    if early_up > max(1, len(ids) // 20):
        failures.append('ended before the speaker did on more than 5% more clips than start (early EOS)')
    if rep > max(1, len(ids) // 10):
        failures.append('repeated trigrams up')
    if chrf_upper < 0:
        failures.append('chrF clearly below start')
    for name in sorted({rows[c]['corpus'] for c in ids}):
        sub = [c for c in ids if rows[c]['corpus'] == name]
        if len(sub) >= 5:
            r = sum(rows[c]['word_count'] for c in sub) / max(1, sum(base[c]['word_count'] for c in sub))
            summary['by_corpus_' + name] = {'clips': len(sub), 'words_vs_base': round(r, 3),
                'chrf': round(sum(rows[c]['chrf'] for c in sub) / len(sub), 2),
                'chrf_base': round(sum(base[c]['chrf'] for c in sub) / len(sub), 2),
                'retention': round(sum(rows[c]['retention'] for c in sub) / len(sub), 3),
                'retention_base': round(sum(base[c]['retention'] for c in sub) / len(sub), 3)}
            if r < .85:
                failures.append(f'words below 0.85 of start on {name}')
    return summary, failures


def stratified(ids, corpus, n):
    """First n ids taken round-robin across corpora (file order inside each), so no corpus is missing from the gate."""
    groups = {}
    for c in ids:
        groups.setdefault(corpus.get(c, 'unknown'), []).append(c)
    out, k = [], 0
    while len(out) < n and any(groups.values()):
        for name in sorted(groups):
            if groups[name] and len(out) < n:
                out.append(groups[name].pop(0))
    return out


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ('root', 'train-ids', 'eval-ids', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--references', type=Path, nargs=2, required=True)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--clips', type=int, default=4, help='groups per step')
    p.add_argument('--group', type=int, default=4)
    p.add_argument('--inner-epochs', type=int, default=1, help='1 = ratio is exactly 1 and the PPO clip never fires (REINFORCE with KL); use >= 2 for the clip to act')
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--min-spread', type=float, default=.05, help='skip groups whose reward range is smaller')
    p.add_argument('--reward', choices=['v1', 'judge'], default='v1')
    p.add_argument('--sd-floor', type=float, default=0., help='advantage divisor floor; 1.0 for the judge reward')
    p.add_argument('--digit-weight', type=float, default=0., help='weight of the verifiable digit-string term (0 = off); clips without a spoken digit string get no term')
    p.add_argument('--sw-reward', type=Path, help='path to sw_reward.py (judge reward)')
    p.add_argument('--early-penalty', type=float, default=.5, help='judge reward: charge per word spoken before the first Hindi word ended (capped at 10 words); the judge cannot see these')
    p.add_argument('--judge-url', default='http://127.0.0.1:8100')
    p.add_argument('--judge-model', default='gemma-4-31B-it-qat-w4a16-ct')
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--alpha', type=float, default=16.)
    p.add_argument('--beta', type=float, default=0.04, help='KL weight to base')
    p.add_argument('--digit-miss-penalty', type=float, default=0., help='reward points subtracted when the spoken digit string is not exact and the judge raised nothing about digits (T-G29, from ajitesh-claude full_v1 audit); 0 = off')
    p.add_argument('--pad-weight', type=float, default=1., help='weight of silent (PAD) frames in the policy term; 1 = every frame equal (T-G23 A/B, ajitesh-claude uses 0.25)')
    p.add_argument('--kl-pad-weight', type=float, default=1., help='weight of silent frames in the KL term; red team says keep 1 so PAD-vs-word drift is not cheap')
    p.add_argument('--norm-const', type=float, default=0., help='fixed frame-count normaliser C (Dr. GRPO, red team T-G23); 0 = per-rollout 1/len. KL weight is 1 on every frame either way')
    p.add_argument('--clip-eps', type=float, default=.2)
    p.add_argument('--temp', type=float, default=.8)
    p.add_argument('--temp-text', type=float, default=.7)
    p.add_argument('--top-k', type=int, default=250)
    p.add_argument('--top-k-text', type=int, default=25)
    p.add_argument('--pad-penalty', type=float, required=True, help='text PAD logit penalty for rollouts, ratio, KL support and the gate; no default: it must equal the shipped decode (2 or 3, hub 67b3) and the eval you gate against')
    p.add_argument('--max-seconds', type=float, default=30., help='skip longer train clips (memory, speed)')
    p.add_argument('--eval-every', type=int, default=10)
    p.add_argument('--eval-clips', type=int, default=20)
    p.add_argument("--kl-stop", type=float, default=.5, help="k3 KL on the sampling distribution, per counted frame")
    p.add_argument('--fail-stop', type=float, default=.25)
    p.add_argument('--seed', type=int, default=1773)
    p.add_argument('--gate-only', action='store_true', help='time the base gate and one step, then stop')
    p.add_argument('--graphs', action='store_true', help='CUDA graphs in rollouts (faster; parity checked first)')
    p.add_argument('--claim-gib', type=float, default=60.)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if a.reward == 'judge' and not a.sd_floor:
        a.sd_floor = 1.0  # judge noise must not be amplified (hub 4586, red team #2)
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError('output exists; use a new --out')
    a.out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    identity = identities(a.root)
    split = a.root / 'splits/split_v1.tsv'
    train_ids = a.train_ids.read_text().split()
    assert_locked_train(train_ids, split)
    eval_ids, refs, eval_manifest, _ = validate_inputs(a.root, a.eval_ids, a.references)
    import csv
    with split.open() as stream:
        corpus = {r['clip_id']: r['corpus'] for r in csv.DictReader(stream, delimiter='\t')}
    eval_ids = stratified(eval_ids, corpus, a.eval_clips)
    wanted = set(train_ids)
    manifest = {}
    with (a.root / 'data200/manifest.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            if r['id'] in wanted:
                manifest[r['id']] = r
    pool = [c for c in train_ids if c in manifest and manifest[c]['duration'] <= a.max_seconds
            and manifest[c].get('sentences') and manifest[c].get('hi_words')]
    if len(pool) < a.clips:
        raise ValueError('too few usable train clips')
    run = {'format': 'mnd-grpo-pilot-v1', 'identities': identity, 'reward': REWARD_SHA,
           'train_ids_sha256': digest(a.train_ids), 'eval_ids_sha256': digest(a.eval_ids),
           'pool': len(pool), 'args': {k: str(v) for k, v in vars(a).items()},
           'source_sha256': {x.name: digest(x) for x in Path(__file__).parent.glob('*.py')}}
    atomic_json(a.out / 'run.json', run)
    if a.reward == 'judge':
        from . import judge_reward as J
        if not a.sw_reward:
            raise ValueError('--sw-reward is required for the judge reward')
        sw = J.load_sw_reward(a.sw_reward)
        judge = J.JudgeClient(sw, a.judge_url, a.judge_model)
        run['judge'] = {'sw_reward_sha256': sw.SHA256, 'model': a.judge_model, 'cfg': J.CFG_R11A}
        atomic_json(a.out / 'run.json', run)
    ci, mimi, lm, tok, conditions = load(a.root, a.device)
    from moshi.run_inference import get_condition_tensors
    group_conditions = get_condition_tensors(ci.model_type, lm, batch_size=a.group, cfg_coef=1)
    pad, eos = tok.pad_id(), tok.eos_id()
    warm, delay = max(lm.delays), lm.delays[0]
    piece = tok.id_to_piece

    def prepare(entry):
        frames = math.ceil((entry['duration'] + TAIL_SECONDS) * 12.5)
        return user_codes(mimi, a.root / 'data200' / entry['audio'], frames, warm, lm.device)

    def gate(tag):
        rows = {}
        for clip in eval_ids:
            user = prepare(eval_manifest[clip])
            tokens, _ = sample_group(lm, ci, conditions, user, pad, 1, temp=1., temp_text=1., top_k=1,
                                     top_k_text=1, greedy=True, eager=not a.graphs, penalty=a.pad_penalty)
            m = generation_metrics(tokens[0].tolist(), pad, eos, tok.decode, duration=eval_manifest[clip]['duration'],
                                   warm=warm, delay=delay)
            m.update(measurements(m['text'], [r[clip] for r in refs]))
            rows[clip] = {k: m[k] for k in ('text', 'word_count', 'empty', 'no_end', 'chrf', 'retention', 'end_minus_input_end_s')}
            rows[clip]['corpus'] = corpus.get(clip, 'unknown')
        atomic_json(a.out / f'eval-{tag}.json', rows)
        return rows

    t_gate = time.time()
    base = gate('base')
    print(json.dumps({'base_gate_seconds': round(time.time() - t_gate, 1), 'clips': len(base)}), flush=True)
    if a.gate_only:
        a.steps = 1
    attach(lm, a.rank, a.alpha)
    params = [x for x in lm.parameters() if x.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=a.lr)
    lm.eval()
    rng = random.Random(a.seed)
    log = (a.out / 'steps.jsonl').open('a')
    stop = None
    for step in range(1, a.steps + 1):
        t0 = time.time()
        memory_guard(lm.device, a.claim_gib)
        disk_guard(a.out)
        batch = []
        for clip in rng.sample(pool, a.clips):
            entry = manifest[clip]
            user = prepare(entry)
            tokens, codes = sample_group(lm, ci, group_conditions, user, pad, a.group, temp=a.temp,
                                         temp_text=a.temp_text, top_k=a.top_k, top_k_text=a.top_k_text,
                                         eager=not a.graphs, penalty=a.pad_penalty)
            rewards, info = [], []
            for g in range(a.group):
                words, times, ended, _ = words_and_times(tokens[g].tolist(), pad, eos, piece, warm, delay)
                s = R.score(entry, words, times, ended)
                rewards.append(s['total'])
                info.append({'words': len(words), 'ended': ended, 'text': ' '.join(words), 'words_list': words,
                             'times': times, 'bleu_monitor': s['final'],
                             **{k: s[k] for k in ('final', 'entity', 'latency', 'guard')}})
            batch.append([clip, user, tokens, codes, rewards, info, None])
        if a.reward == 'judge':
            items = [J.to_item(b[0], manifest[b[0]]['hi_words'], x['words_list'], x['times']) for b in batch for x in b[5]]
            verdicts = judge(items)
            scored = J.score_items(sw, items, verdicts, [x['ended'] for b in batch for x in b[5]])
            k = 0
            for b in batch:
                b[4] = [None if scored[k + g]['total'] is None else scored[k + g]['total'] - a.early_penalty * min(10, J.early_words(manifest[b[0]]['hi_words'], b[5][g]['times']))
                        for g in range(a.group)]
                for g in range(a.group):
                    b[5][g]['judge'] = {key: scored[k + g][key] for key in ('q', 'lag', 'missing', 'wrong')}
                k += a.group
        if a.digit_weight:
            for b in batch:
                hindi = [w['w'] for w in manifest[b[0]]['hi_words']]
                for g in range(a.group):
                    d = D.score(hindi, ' '.join(b[5][g]['words_list']))
                    b[5][g]['digits'] = d and {k: d[k] for k in ('runs', 'exact', 'partial', 'extra_digits')}
                    if d and b[4][g] is not None:
                        b[4][g] += a.digit_weight * d['term']
                        if a.digit_miss_penalty:
                            j = b[5][g].get('judge') or {}
                            flagged = D.judge_flagged_digits([str(x) for x in list(j.get('missing') or []) + list(j.get('wrong') or [])])
                            b[4][g] -= D.unflagged_digit_penalty(d, flagged, a.digit_miss_penalty)
        for b in batch:
            b[6] = group_advantages(b[4], a.min_spread, sd_floor=a.sd_floor)
        batch = [tuple(b) for b in batch]
        groups = [b for b in batch if b[6] is not None]
        n_roll = len(groups) * a.group or 1   # each rollout counts once, however long it is (red team #5)
        stats = {'kl': 0., 'clipped': 0., 'loss': 0., 'dropped_frames': 0.}
        olds = {}
        with torch.no_grad():
            for i, (clip, user, tokens, codes, _, _, _) in enumerate(groups):
                for g in range(a.group):
                    logits = text_logits(lm, conditions, user, tokens[g], codes[g])
                    support = support_of(logits, pad, a.pad_penalty, a.top_k_text)
                    olds[i, g] = (sampling_logq(logits, tokens[g], pad, a.pad_penalty, a.temp_text, support), support)
        for epoch in range(a.inner_epochs):
            optimizer.zero_grad(set_to_none=True)
            for i, (clip, user, tokens, codes, _, _, adv) in enumerate(groups):
                for g in range(a.group):
                    mask = loss_mask(tokens[g], eos, warm).to(lm.device)
                    old, support = olds[i, g]
                    with torch.no_grad(), adapter_off(lm):
                        ref = sampling_logq(text_logits(lm, conditions, user, tokens[g], codes[g]),
                                            tokens[g], pad, a.pad_penalty, a.temp_text, support)
                    logits = text_logits(lm, conditions, user, tokens[g], codes[g])
                    new = sampling_logq(logits, tokens[g], pad, a.pad_penalty, a.temp_text, support)
                    old, new, ref, mask, dropped = finite_terms(old, new, ref, mask)
                    stats['dropped_frames'] += dropped
                    ratio = (new - old).exp()
                    A = float(adv[g])
                    surrogate = torch.minimum(ratio * A, ratio.clamp(1 - a.clip_eps, 1 + a.clip_eps) * A)
                    # k3 estimate of KL(policy || base) on the SAMPLING distribution (the one sampled from),
                    # with the top-k support fixed from the old logits for both
                    d = ref - new
                    kl = d.exp() - d - 1
                    weight = (1. / a.norm_const if a.norm_const > 0 else 1. / max(1, int(mask.sum()))) / n_roll
                    spoken = ((tokens[g].to(mask.device) > pad) | (tokens[g].to(mask.device) == eos)).float()
                    w_pol = spoken + (1 - spoken) * a.pad_weight
                    w_kl = spoken + (1 - spoken) * a.kl_pad_weight
                    loss = ((-surrogate * w_pol + a.beta * kl * w_kl) * mask).sum() * weight
                    if not torch.isfinite(loss):
                        raise ValueError('nonfinite loss')
                    loss.backward()
                    stats['loss'] += float(loss)
                    stats['kl'] += float((kl * mask).sum()) * weight
                    stats['clipped'] += float((((ratio - 1).abs() > a.clip_eps) & mask).sum()) * weight
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.)) if groups else 0.
            if groups:
                optimizer.step()
        rollouts = [x for b in batch for x in b[5]]
        for x in rollouts:
            x.pop('words_list', None), x.pop('times', None)
        lengths = [int(counted(b[2][g], eos).sum()) for b in batch for g in range(a.group)]
        record = {'step': step, 'seconds': round(time.time() - t0, 1), 'groups_used': len(groups),
                  'groups_skipped': len(batch) - len(groups), 'grad_norm': norm if groups else None,
                  'reward_mean': (lambda xs: sum(xs) / len(xs) if xs else None)([r for b in batch for r in b[4] if r is not None]),
                  'reward_spread_mean': sum(max(b[4]) - min(b[4]) for b in batch if None not in b[4]) / max(1, sum(None not in b[4] for b in batch)),
                  'groups_range_below_0.5': sum(None not in b[4] and max(b[4]) - min(b[4]) < .5 for b in batch),
                  'unparsed_verdicts': sum(r is None for b in batch for r in b[4]),
                  'judge_errors': getattr(judge, 'errors', 0) if a.reward == 'judge' else 0,
                  'bleu_monitor': sum(x['bleu_monitor'] for x in rollouts) / len(rollouts),
                  'unfinished': sum(not x['ended'] for x in rollouts) / len(rollouts),
                  'empty': sum(x['words'] == 0 for x in rollouts) / len(rollouts),
                  'counted_frames_mean': sum(lengths) / len(lengths),
                  'digit_exact_mean': (lambda xs: sum(xs) / len(xs) if xs else None)([x['digits']['exact'] for x in rollouts if x.get('digits')]),
                  'digit_clips_in_batch': sum(1 for x in rollouts if x.get('digits')),
                  **{k: round(v / max(1, a.inner_epochs), 6) for k, v in stats.items()},
                  'clips': [b[0] for b in batch]}
        log.write(json.dumps(record) + '\n')
        log.flush()
        print(json.dumps({k: v for k, v in record.items() if k != 'clips'}), flush=True)
        if record['kl'] > a.kl_stop:
            stop = 'kl above limit'
        elif record['unfinished'] > a.fail_stop or record['empty'] > a.fail_stop:
            stop = 'too many empty or unfinished rollouts'
        if step % a.eval_every == 0 or step == a.steps or stop:
            rows = gate(f'step{step:04d}')
            summary, failures = gate_verdict(rows, base)
            summary['step'] = step
            summary['failures'] = failures
            # the checkpoint is saved AFTER its gate and named by the verdict (red team #4)
            tag = 'adapter' if not failures else 'REJECTED'
            save(lm, a.out / f'{tag}-step-{step:04d}.pt',
                 {'identities': identity, 'schedule': 'grpo', 'audio_input': 'own', 'rank': a.rank,
                  'alpha': a.alpha, 'step': step, 'run': run, 'gate': summary})
            log.write(json.dumps({'gate': summary}) + '\n')
            log.flush()
            print(json.dumps({'gate': summary}), flush=True)
            if failures:
                stop = stop or 'free-decode gate failed: ' + '; '.join(failures)
        if stop:
            print(json.dumps({'stopped': stop, 'step': step}), flush=True)
            break
    log.close()


if __name__ == '__main__':
    main()

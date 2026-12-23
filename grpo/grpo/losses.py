"""CPU-side losses for the text stream: GRPO, CPO/DPO pairs, lookahead KL. Draft v0, 20 Nov.

Status: checked on synthetic tensors only (tests/losses/run_checks.py). Never run on model output.

Interface agreed on issue 5 (comments 7038529190, 7038541049). Per rollout the node side hands over:
  logits  [T, V]  text-stream logits per frame, BEFORE temperature and top-k
  tokens  [T]     sampled text token ids (PAD frames included: waiting is a decision)
  mask    [T]     1 for frames that count, 0 for padding after the end
  temp, top_k     the text sampling settings used for the rollout
Audio token ids are stored by the node side for replay; no loss here reads them.

Choices that are ours and untested:
  * Log-probs are of the SAMPLED distribution q (temperature, then top-k, renormalised), on both
    the old and the new policy, so the ratio is on-policy. Raw log-softmax on both sides is not.
  * The top-k support is fixed from the OLD (rollout) logits and reused for the new policy. With
    the new policy's own top-k, a sampled token can fall outside it and get probability zero,
    which gives no usable gradient. This fixed support is a surrogate, exact only while the two
    top-k sets agree. `support_drift` reports how often they do not.
  * Guard for preference pairs (`pick_pairs`) is a minimum reward gap plus a floor on the winner.
    It is my stand-in for the "quintile guard"; NaturalFlow's exact rule has not been re-read.
"""
import torch
import torch.nn.functional as F


def support_mask(old_logits, top_k):
    """[T, V] bool, True on the top-k tokens of the rollout policy. top_k None or 0 = all."""
    if not top_k or top_k >= old_logits.shape[-1]:
        return torch.ones_like(old_logits, dtype=torch.bool)
    idx = old_logits.topk(top_k, dim=-1).indices
    return torch.zeros_like(old_logits, dtype=torch.bool).scatter_(-1, idx, True)


def sampled_logprob(logits, tokens, temp, support):
    """log q(token) per frame under temperature `temp` restricted to `support`. Returns [T]."""
    assert temp > 0, "training rollouts must be sampled with temp > 0 (greedy presets have no ratio)"
    z = (logits / temp).masked_fill(~support, float("-inf"))
    return F.log_softmax(z, dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def support_drift(new_logits, old_logits, top_k):
    """Share of frames where the new policy's top-k set differs from the old one's."""
    if not top_k or top_k >= old_logits.shape[-1]:
        return 0.0
    a = support_mask(old_logits, top_k)
    b = support_mask(new_logits, top_k)
    return (a != b).any(-1).float().mean().item()


def group_advantages(rewards, eps=1e-6, clip=5.0):
    """rewards [G] for one clip's attempts -> standardised advantages [G], or None if no spread.

    None means: skip this group (all attempts scored the same, so there is nothing to learn).
    """
    sd = rewards.std(unbiased=False)
    if sd < eps:
        return None
    return ((rewards - rewards.mean()) / sd).clamp(-clip, clip)


def grpo_loss(new_logits, old_logits, tokens, mask, rewards, temp, top_k,
              clip_eps=0.2, adv_clip=5.0, frame_weight=None):
    """Clipped surrogate for ONE group. Shapes: logits [G, T, V], tokens/mask [G, T], rewards [G].

    Per-frame ratios (not one ratio per sequence), averaged over counted frames.
    frame_weight [G, T], optional: 1 near timing decisions, 0 elsewhere (event-window variant).
    Returns (loss, info). loss is None when the group has no reward spread.
    """
    adv = group_advantages(rewards, clip=adv_clip)
    if adv is None:
        return None, {"skipped": True}
    sup = support_mask(old_logits, top_k)
    with torch.no_grad():
        old_lp = sampled_logprob(old_logits, tokens, temp, sup)
    new_lp = sampled_logprob(new_logits, tokens, temp, sup)
    w = mask.float() if frame_weight is None else mask.float() * frame_weight
    ratio = (new_lp - old_lp).exp()
    a = adv.unsqueeze(-1)
    surr = torch.minimum(ratio * a, ratio.clamp(1 - clip_eps, 1 + clip_eps) * a)
    loss = -(surr * w).sum() / w.sum().clamp(min=1)
    info = {"skipped": False,
            "clipped_share": (((ratio - 1).abs() > clip_eps).float() * w).sum().item() / max(w.sum().item(), 1),
            "support_drift": support_drift(new_logits.detach(), old_logits, top_k)}
    return loss, info


def seq_logprob(logits, tokens, mask, temp, support):
    """Sum of sampled-distribution log-probs over counted frames. [G, T, V] -> [G]."""
    return (sampled_logprob(logits, tokens, temp, support) * mask.float()).sum(-1)


def pick_pairs(rewards, min_gap, winner_floor):
    """rewards [G] -> (winner index, loser index) or None.

    Winner = best attempt, loser = worst. No pair unless the gap is at least `min_gap` and the
    winner scores at least `winner_floor`: a pair of two bad attempts teaches the less bad one.
    """
    w, l = int(rewards.argmax()), int(rewards.argmin())
    if rewards[w] - rewards[l] < min_gap or rewards[w] < winner_floor:
        return None
    return w, l


def dpo_loss(new_lp_w, new_lp_l, ref_lp_w, ref_lp_l, beta=0.1):
    """DPO (2305.18290) on sequence log-probs. ref = frozen start policy (adapter off)."""
    return -F.logsigmoid(beta * ((new_lp_w - ref_lp_w) - (new_lp_l - ref_lp_l))).mean()


def cpo_loss(new_lp_w, new_lp_l, n_frames_w, n_frames_l, beta=1.0, per_frame=True):
    """CPO (2401.08417): preference term with no reference model, plus likelihood on the winner.

    per_frame=True (default): both terms use log-prob PER COUNTED FRAME, so a 375-frame attempt
    and a 60-frame attempt are on the same scale and beta is not saturated by length. beta 1.0
    is a first guess for that scale. per_frame=False gives the summed form (beta then needs to
    be far smaller); kept only so the two can be compared.
    """
    if per_frame:
        w, l = new_lp_w / n_frames_w, new_lp_l / n_frames_l
    else:
        w, l = new_lp_w, new_lp_l
    prefer = -F.logsigmoid(beta * (w - l)).mean()
    nll = -w.mean()
    return prefer + nll, {"prefer": prefer.item(), "nll": nll.item()}


def lookahead_kl(teacher_logits, student_logits, mask, cap_nats=10.0):
    """Forward KL(teacher || student) per frame on raw text logits, [.., T, V].

    Frames whose KL exceeds `cap_nats` are dropped (DIAL-S2ST masks text terms above 10 nats,
    per our notes). Forward direction on purpose: the paper reports reverse KL collapsing to
    silence. Returns (loss, share of counted frames dropped by the cap).
    """
    t = F.log_softmax(teacher_logits.detach(), dim=-1)
    s = F.log_softmax(student_logits, dim=-1)
    kl = (t.exp() * (t - s)).sum(-1)
    keep = mask.float() * (kl.detach() <= cap_nats).float()
    dropped = 1 - keep.sum().item() / max(mask.float().sum().item(), 1)
    return (kl * keep).sum() / keep.sum().clamp(min=1), dropped

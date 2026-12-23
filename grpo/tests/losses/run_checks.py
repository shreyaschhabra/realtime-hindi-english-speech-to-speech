"""Checks for grpo/losses.py on synthetic tensors. Run: python3 tests/losses/run_checks.py"""
import math, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from grpo import losses as L

torch.manual_seed(0)
res = []
def check(name, ok, detail=""):
    res.append(ok); print(("PASS" if ok else "FAIL"), name, detail)

# 1. worked example from the 20 Nov correction: p=(.8,.2), T=.5 -> q=(16/17, 1/17)
lg = torch.tensor([[math.log(.8), math.log(.2)]])
q = L.sampled_logprob(lg, torch.tensor([0]), 0.5, L.support_mask(lg, None)).exp().item()
check("temperature example", abs(q - 16/17) < 1e-6, f"q={q:.6f}")

# 2. top-k: token outside the support has probability zero, inside ones renormalise to 1
lg = torch.randn(4, 50); sup = L.support_mask(lg, 5)
tot = sum(L.sampled_logprob(lg, torch.full((4,), v), 0.8, sup).exp() for v in range(50))
check("top-k renormalises", torch.allclose(tot, torch.ones(4), atol=1e-5) and int(sup.sum()) == 20)

G, T, V = 4, 30, 40
old = torch.randn(G, T, V)
sup = L.support_mask(old, 10)
toks = torch.distributions.Categorical(logits=(old / 0.8).masked_fill(~sup, -1e9)).sample()
mask = torch.ones(G, T); mask[1, 20:] = 0
rew = torch.tensor([0.9, 0.1, 0.5, 0.4])

# 3. no spread -> group skipped
loss, info = L.grpo_loss(old.clone(), old, toks, mask, torch.full((G,), 0.3), 0.8, 10)
check("zero-spread group skipped", loss is None and info["skipped"])

# 4. new == old -> ratio 1, loss = -mean advantage over frames, nothing clipped, no drift
loss, info = L.grpo_loss(old.clone(), old, toks, mask, rew, 0.8, 10)
adv = L.group_advantages(rew)
exp = -(adv.unsqueeze(-1) * mask).sum() / mask.sum()
check("ratio 1 at start", abs(loss.item() - exp.item()) < 1e-5 and info["clipped_share"] == 0 and info["support_drift"] == 0)

# 5. gradient steps raise the best attempt's log-prob and lower the worst's
new = old.clone().requires_grad_(True)
before = L.seq_logprob(new, toks, mask, 0.8, sup).detach()
opt = torch.optim.SGD([new], lr=5.0)
for _ in range(5):
    opt.zero_grad(); l, _ = L.grpo_loss(new, old, toks, mask, rew, 0.8, 10); l.backward(); opt.step()
after = L.seq_logprob(new, toks, mask, 0.8, sup).detach()
check("best up, worst down", after[0] > before[0] and after[1] < before[1], f"best {before[0]:.2f}->{after[0]:.2f} worst {before[1]:.2f}->{after[1]:.2f}")

# 6. masked frames carry no gradient
check("masked frames no gradient", new.grad[1, 20:].abs().sum().item() == 0)

# 7. frame_weight restricts the loss to chosen frames
new = old.clone().requires_grad_(True); fw = torch.zeros(G, T); fw[:, :5] = 1
l, _ = L.grpo_loss(new, old, toks, mask, rew, 0.8, 10, frame_weight=fw); l.backward()
check("event window respected", new.grad[:, 5:].abs().sum().item() == 0 and new.grad[:, :5].abs().sum().item() > 0)

# 8. pair guard
check("pair picked", L.pick_pairs(rew, 0.2, 0.5) == (0, 1))
check("pair refused, small gap", L.pick_pairs(torch.tensor([.5, .45, .48]), 0.2, 0.3) is None)
check("pair refused, weak winner", L.pick_pairs(torch.tensor([.3, .0, .1]), 0.2, 0.5) is None)

# 9. DPO: log 2 at start; falls when the winner gains on the loser
z = torch.zeros(3)
check("dpo log2 at start", abs(L.dpo_loss(z, z, z, z).item() - math.log(2)) < 1e-6)
check("dpo falls when winner gains", L.dpo_loss(z + 5, z - 5, z, z).item() < math.log(2))

# 10. CPO: preference term log 2 when equal per frame; likelihood term is the winner's per frame
n6 = torch.tensor([6.0])
l, d = L.cpo_loss(torch.tensor([-12.0]), torch.tensor([-12.0]), n6, n6)
check("cpo parts", abs(d["prefer"] - math.log(2)) < 1e-6 and abs(d["nll"] - 2.0) < 1e-6)
# same per-frame quality, long (375 frames) vs short (60 frames) winner: per-frame form gives the
# same loss; the summed form does not, and its preference term saturates
vals = {}
for n in (375.0, 60.0):
    nw = torch.tensor([n])
    vals[n] = (L.cpo_loss(-0.2 * nw, -0.5 * nw, nw, nw)[1], L.cpo_loss(-0.2 * nw, -0.5 * nw, nw, nw, per_frame=False)[1])
pf_same = abs(vals[375.0][0]["prefer"] - vals[60.0][0]["prefer"]) < 1e-6 and abs(vals[375.0][0]["nll"] - vals[60.0][0]["nll"]) < 1e-6
sum_diff = abs(vals[375.0][1]["nll"] - vals[60.0][1]["nll"]) > 10 and vals[375.0][1]["prefer"] < 1e-6
check("cpo length-invariant per frame", pf_same and sum_diff, f"per-frame prefer={vals[375.0][0]['prefer']:.4f}; summed nll {vals[375.0][1]['nll']:.0f} vs {vals[60.0][1]['nll']:.0f}")
# a longer loser must not win or lose on length alone
nw, nl = torch.tensor([60.0]), torch.tensor([375.0])
check("cpo unequal lengths", abs(L.cpo_loss(-0.3 * nw, -0.3 * nl, nw, nl)[1]["prefer"] - math.log(2)) < 1e-6)

# 10b. temperature 0 is refused
try:
    L.sampled_logprob(torch.randn(2, 5), torch.tensor([0, 1]), 0.0, torch.ones(2, 5, dtype=torch.bool)); ok = False
except AssertionError:
    ok = True
check("temp 0 refused", ok)

# 11. lookahead KL: zero for identical, positive otherwise, capped frames dropped, no teacher gradient
t = torch.randn(2, 10, V); m = torch.ones(2, 10)
l0, dr0 = L.lookahead_kl(t, t.clone(), m)
check("kl zero when identical", abs(l0.item()) < 1e-6 and dr0 == 0)
s = t.clone(); s[0, 0] = -t[0, 0] * 30
l1, dr1 = L.lookahead_kl(t, s, m)
check("kl cap drops the extreme frame", abs(dr1 - 1/20) < 1e-6 and abs(l1.item()) < 1e-6, f"dropped={dr1:.3f}")
tt = t.clone().requires_grad_(True); ss = torch.randn(2, 10, V, requires_grad=True)
l2, _ = L.lookahead_kl(tt, ss, m); l2.backward()
check("kl positive, student-only gradient", l2.item() > 0 and tt.grad is None and ss.grad.abs().sum() > 0)

# 12. support drift is reported when the new policy's top-k set moves
check("support drift seen", L.support_drift(torch.randn(G, T, V), old, 10) > 0.9)

print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)

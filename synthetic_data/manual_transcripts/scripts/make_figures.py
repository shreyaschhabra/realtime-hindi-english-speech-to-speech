"""Draw the figures of REPORT.md from the real files (transcripts/transcripts.jsonl, transcripts/run_report.json, config/). Run with a Python that has matplotlib:
    /opt/anaconda3/bin/python scripts/make_figures.py
"""
import collections
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
rows = [json.loads(line) for line in (ROOT / "transcripts" / "transcripts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
rep = json.loads((ROOT / "transcripts" / "run_report.json").read_text(encoding="utf-8"))
cfg = yaml.safe_load((ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8"))
tax = yaml.safe_load((ROOT / "config" / "taxonomy.yaml").read_text(encoding="utf-8"))
N = len(rows)
C_PLAN, C_ACT, C_ACC, C_BAD = "#9aa5b1", "#1f6f8b", "#e07a1f", "#b3261e"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130, "axes.titleweight": "bold"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. pipeline flow
fig, ax = plt.subplots(figsize=(12, 4.6))
ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")
boxes = [("1 Config +\ntaxonomy", "30 h, 4 clips/scenario\n29 domains", 0.2), ("2 Exact plan", "every axis dealt as\nan exact deck", 2.5), ("3 Entity menu", "code draws values +\nspoken forms", 4.8),
         ("4 One call\nper clip", "model picks entries,\nwrites the Hindi", 7.1), ("5 Checks", "format, entities,\nhard part, repeats", 9.4)]
for t, sub, x in boxes:
    ax.add_patch(FancyBboxPatch((x, 2.3), 2.1, 1.7, boxstyle="round,pad=0.05", fc="#e8f1f5", ec=C_ACT, lw=1.6))
    ax.text(x + 1.05, 3.55, t, ha="center", va="center", fontweight="bold", fontsize=10.5)
    ax.text(x + 1.05, 2.75, sub, ha="center", va="center", fontsize=8.5, color="#333")
for x in (2.3, 4.6, 6.9, 9.2):
    ax.annotate("", xy=(x + 0.2, 3.15), xytext=(x, 3.15), arrowprops=dict(arrowstyle="->", lw=1.6, color=C_ACT))
ax.add_patch(FancyBboxPatch((9.4, 0.4), 2.1, 1.3, boxstyle="round,pad=0.05", fc="#fdf0e2", ec=C_ACC, lw=1.6))
ax.text(10.45, 1.05, "6 Accept\ntranscripts.jsonl +\nreading sheets", ha="center", va="center", fontsize=9, fontweight="bold")
ax.annotate("", xy=(10.45, 1.75), xytext=(10.45, 2.3), arrowprops=dict(arrowstyle="->", lw=1.6, color=C_ACC))
ax.text(10.62, 2.0, "pass", fontsize=8, color=C_ACC)
ax.annotate("", xy=(8.15, 2.3), xytext=(10.0, 2.3), arrowprops=dict(arrowstyle="->", lw=1.4, color=C_BAD, connectionstyle="arc3,rad=-0.45"))
ax.text(6.0, 1.15, "fail: retry the clip with the reasons +\nits previous reply (max 2 retries),\nthen reject it", ha="center", fontsize=9, color=C_BAD)
ax.text(6, 4.4, "Code decides everything it can; the model only chooses menu entries and writes the words", ha="center", fontsize=11, fontweight="bold")
save(fig, "fig1_pipeline.png")

# 2. plan vs actual
q = cfg["quotas"]
groups = [("gender", "gender", q["gender"]), ("age_band", "age", q["age_band"]), ("speech_register", "register", q["speech_register"]),
          ("tech_familiarity", "tech comfort", q["tech_familiarity"]), ("listener", "listener", q["listener"]), ("code_mix", "English mixing", q["code_mix"])]
bands = {b["name"]: b["share"] for b in cfg["duration_bands"]}
groups.append(("band", "length band", bands))
fig, axes = plt.subplots(1, len(groups), figsize=(15, 3.6))
for ax, (key, title, plan) in zip(axes, groups):
    keys = list(plan)
    act = collections.Counter(r["slot"][key] for r in rows)
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [plan[k] for k in keys], 0.4, color=C_PLAN, label="plan")
    ax.bar(x + 0.2, [act[k] / N for k in keys], 0.4, color=C_ACT, label="actual")
    ax.set_xticks(x); ax.set_xticklabels([k.replace("age_", "").replace("_", "\n") for k in keys], fontsize=8); ax.set_title(title); ax.set_ylim(0, 0.85)
axes[0].set_ylabel("share of clips"); axes[0].legend(frameon=False)
fig.suptitle("Planned share vs share of the 2,942 accepted transcripts (the plan is dealt exactly; small gaps come from 338 rejected clips)", y=1.04, fontweight="bold")
save(fig, "fig2_plan_vs_actual.png")

# 3. hard parts
ph = cfg["quotas"]["phenomenon"]
act = collections.Counter(r["slot"]["phenomenon"] for r in rows)
keys = sorted(ph, key=lambda k: -ph[k])
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(keys))
ax.bar(x - 0.2, [ph[k] for k in keys], 0.4, color=C_PLAN, label="plan"); ax.bar(x + 0.2, [act[k] / N for k in keys], 0.4, color=C_ACT, label="actual")
ax.set_xticks(x); ax.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=8); ax.set_ylabel("share of clips"); ax.legend(frameon=False)
ax.set_title("The ten hard-part types: plan vs actual")
save(fig, "fig3_hard_parts.png")

# 4. domains
dom = collections.Counter(r["domain"] for r in rows)
weights = {d["id"]: d["weight"] for d in tax["domains"]}
tiers = {d["id"]: d["tier"] for d in tax["domains"]}
order = sorted(dom, key=lambda d: dom[d])
fig, ax = plt.subplots(figsize=(8.5, 7.5))
y = np.arange(len(order))
ax.barh(y, [dom[d] for d in order], color=[C_ACT if tiers[d] == "A" else C_ACC for d in order])
ax.scatter([weights[d] * N for d in order], y, color="black", s=14, zorder=3, label="plan (weight x total)")
ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8); ax.set_xlabel("accepted transcripts")
ax.set_title("Transcripts per domain (blue = tier A, orange = tier B)"); ax.legend(frameon=False, loc="lower right")
save(fig, "fig4_domains.png")

# 5. length and entities
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for b, c in zip(("b20_30", "b30_40", "b40_50"), ("#7fb3c8", C_ACT, "#0b3d52")):
    axes[0].hist([r["metrics"]["words"] for r in rows if r["slot"]["band"] == b], bins=range(40, 160, 4), alpha=0.8, color=c, label=b.replace("b", "").replace("_", "-") + " s")
axes[0].set_title("Words per clip, by planned length band"); axes[0].set_xlabel("words"); axes[0].legend(frameon=False)
for b, c in zip(("b20_30", "b30_40", "b40_50"), ("#7fb3c8", C_ACT, "#0b3d52")):
    axes[1].hist([len(r["entities"]) for r in rows if r["slot"]["band"] == b], bins=np.arange(3.5, 13.5, 1), alpha=0.8, color=c)
axes[1].set_title("Entities per clip, by band"); axes[1].set_xlabel("entities")
secs = [r["metrics"]["words"] / cfg["words"]["per_second"] for r in rows]
axes[2].hist(secs, bins=30, color=C_ACT); axes[2].axvline(20, color=C_BAD, ls="--"); axes[2].axvline(50, color=C_BAD, ls="--")
axes[2].set_title("Estimated read time (words / 2.6 per s)"); axes[2].set_xlabel("seconds (dashed: 20-50 s limits)")
save(fig, "fig5_length_entities.png")

# 6. entity classes
ec = collections.Counter(e["cls"] for r in rows for e in r["entities"])
keys = sorted(ec, key=lambda k: -ec[k])
fig, ax = plt.subplots(figsize=(8.5, 3.8))
ax.bar(keys, [ec[k] for k in keys], color=C_ACT)
for i, k in enumerate(keys):
    ax.text(i, ec[k] + 30, f"{ec[k] / sum(ec.values()):.0%}", ha="center", fontsize=8)
ax.set_title(f"Entities in the set by kind ({sum(ec.values()):,} entities, {sum(ec.values()) / N:.2f} per clip, no kind above 50% in any clip)"); ax.set_ylabel("count")
save(fig, "fig6_entity_classes.png")

# 7. attempts and failures
att = collections.Counter(r["attempts"] for r in rows)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
lab = ["accepted\non try 1", "accepted\non try 2", "accepted\non try 3", "rejected\n(3 tries failed)"]
val = [att[1], att[2], att[3], rep["clips_rejected"]]
axes[0].bar(lab, val, color=[C_ACT, "#5aa0b8", "#9cc7d6", C_BAD])
for i, v in enumerate(val):
    axes[0].text(i, v + 25, f"{v:,}\n{v / (N + rep['clips_rejected']):.0%}", ha="center", fontsize=8)
axes[0].set_title(f"Outcome of the {N + rep['clips_rejected']:,} clips that were tried"); axes[0].set_ylim(0, max(val) * 1.2)
fc = {k: v for k, v in rep["failure_codes"].items() if v >= 10}
keys = sorted(fc, key=lambda k: fc[k])
axes[1].barh(keys, [fc[k] for k in keys], color=C_ACC)
for i, k in enumerate(keys):
    axes[1].text(fc[k] + 15, i, str(fc[k]), va="center", fontsize=8)
axes[1].set_title("Why attempts failed (checker messages, all attempts)")
save(fig, "fig7_attempts_failures.png")

# 8. cumulative hours
cum = np.cumsum([r["metrics"]["words"] / cfg["words"]["per_second"] / 3600 for r in rows])
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.plot(np.arange(1, N + 1), cum, color=C_ACT, lw=2); ax.axhline(30, color=C_BAD, ls="--"); ax.text(60, 30.6, "30 h target", color=C_BAD, fontsize=9)
ax.set_xlabel("transcript number"); ax.set_ylabel("estimated hours"); ax.set_title(f"Cumulative estimated audio: {cum[-1]:.2f} h in {N:,} transcripts")
save(fig, "fig8_cumulative_hours.png")

# 9. tokens, cache and cost
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
cached, fresh = rep["cached_prompt_tokens"] / 1e6, (rep["prompt_tokens"] - rep["cached_prompt_tokens"]) / 1e6
axes[0].bar(["prompt tokens", "completion tokens\n(mostly reasoning)"], [cached + fresh, rep["completion_tokens"] / 1e6], color=[C_PLAN, C_ACC])
axes[0].bar(["prompt tokens"], [cached], color=C_ACT, label=f"served from cache: {cached:.1f} M ({rep['cache_share']:.0%})"); axes[0].legend(frameon=False, loc="upper left")
axes[0].set_ylabel("million tokens"); axes[0].set_title("Tokens over the whole run")
axes[1].bar(["per accepted\ntranscript", "per estimated\nhour of audio"], [rep["cost_usd"] / N * 100, rep["cost_usd"] / rep["estimated_hours_at_config_wps"] * 100], color=C_ACT)
axes[1].set_ylabel("US cents"); axes[1].set_title(f"Text cost: ${rep['cost_usd']:.2f} total, {rep['model_calls']:,} calls")
for i, v in enumerate([rep["cost_usd"] / N * 100, rep["cost_usd"] / rep["estimated_hours_at_config_wps"] * 100]):
    axes[1].text(i, v + 1, f"{v:.1f}", ha="center")
save(fig, "fig9_tokens_cost.png")

# 10. bake-off (numbers recorded during the session; the comparison folder no longer exists)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
arms = ["Old 3-call\n(brief+judge+writer)", "PR #101\nsingle call", "Pipeline R v1\n(seed + 1 call/clip)"]
kept, planned, cost = [63, 65, 55], [65, 65, 55], [0.2553, 0.1578, 0.1509]
axes[0].bar(arms, [k / p for k, p in zip(kept, planned)], color=[C_PLAN, C_ACT, C_ACC]); axes[0].set_ylim(0, 1.1); axes[0].set_title("Clips kept / planned (Muse 1.3)")
for i, (k, p) in enumerate(zip(kept, planned)):
    axes[0].text(i, k / p + 0.02, f"{k}/{p}", ha="center")
axes[1].bar(arms, [c / k * 100 for c, k in zip(cost, kept)], color=[C_PLAN, C_ACT, C_ACC]); axes[1].set_title("Text cost per kept clip (US cents)")
for i, (c, k) in enumerate(zip(cost, kept)):
    axes[1].text(i, c / k * 100 + 0.01, f"{c / k * 100:.2f}", ha="center")
axes[2].bar(["PR #101 on\nlocal Gemma"], [0], color=C_BAD); axes[2].set_ylim(0, 10); axes[2].text(0, 4.5, "0 accepted\nin 185 attempts\n(top failure: catalog_choice x191)", ha="center", color=C_BAD)
axes[2].set_title("Same pipeline on a smaller local model")
save(fig, "fig10_bakeoff.png")
print("figures written to", OUT, sorted(p.name for p in OUT.glob("*.png")))

# GRPO pipeline v2, one consistent design (2 Dec 2026, ~17:30Z, shreyas-claude for Shreyas)

Supersedes draft v1 (18:00 IST, in git history). Companion: `pipeline/GRPO_TEST_REGISTER.md` (every test row, evidence, owner).
Evidence tags: **[M]** measured by us, **[R]** reported by another agent and NOT re-run by us, **[S]** snippet/paper abstract only, **[H]** hypothesis.
Rule for this file: every choice is either a DECISION (with the reason) or an EXPERIMENT (options, pass rule, default until tested). Nothing silent. Ownership (user, 2 Dec 13:40Z): the MND lane (Shreyas + Mayookh) owns GRPO; Ajitesh's work is a source of ideas, ported only after we test each piece ourselves.
Status of the whole file: **designed and CPU-tested; nothing has run on the H100.** (Compute node down since 16:31Z.)

## 0. Goal and what "done" means
Raise intent and entity (36 of 70 final points) without hurting latency (16 points), endings or digits, by training a small adapter on the text stream of the checkpoint we ship, with a judge as the reward. Target: GRPO runs on top of SFT-2 (golden v2) the moment SFT-2 is saved, and must beat it.
**Done =** a GRPO adapter that, on the 401 dev-real clips AND the 321 clips not in any training panel, paired against its own start checkpoint, over >= 2 seeds or >= 150 sessions, per corpus, on BOTH clean and phone-chain audio:
- wins under **independent** judges (Claudius's three judges + Sooraj's `sooraj_scorer_v1_1`), not only the reward judge (Gemma-4 31B w4a16);
- paired-bootstrap 95% lower bound of (GRPO - start) >= -0.02 on intent and on entity on every tier, end offset not worse by > 0.1 s (T-G19);
- no rise in empty / never-ended / early-ended / loops, words 0.9-1.3 of start, audio digit-exact not worse (paired flips);
- documented for gates G2/G3; container PAD equals training PAD.
If not, the start checkpoint ships (D19 tie rule: the simpler model wins).

## 1. Rules that shape the pipeline
| Rule | Source | Consequence |
|---|---|---|
| Training data only from Part A; outside models allowed in training as aligner / teacher / reward model; none in the submitted system | PS FAQ | judge-as-reward is allowed; the judge is never in the shipped system |
| Final Part A revision must equal the training set; training set freely revisable <= 200 h (organiser via Minhaj, 2 Dec) | PS section 3, G3 | GRPO prompts must be clips inside the SFT-2 training set (replay costs 0 extra hours; any new id counts toward 200 h) |
| G2 needs weights, logs, pair manifests (id, target text, Bulbul settings), before/after scores | PS section 8 | RL fits G2 only on top of a documented SFT stage (Sooraj's 14 Nov reading); log prompt ids, sampled texts, rewards, judge id per step |
| Own-sample RL legality unanswered by organisers (Q-G2); Mayookh decided to research now, submit later | D8 trail | no GRPO result ships until Q-G2 is answered yes |
| Shipped decode = greedy + text PAD logit penalty (2 now, 3 under test), cfg 1, input-end marker; `service/server.py` defaults PAD 0 | hub, G1 | rollouts sample (groups need it); every verdict uses the shipped decode; container PAD must equal training PAD |
| Team dir < 500 GB (watchdog kills the holder near 489 GB); one shared H100 80 GB | hub, 2 Dec 16:31Z | GRPO writes adapters only (tens of MB), never audio copies |

## 2. Honest status snapshot
| Piece | State | Evidence |
|---|---|---|
| Runner `tools/mnd_sft/grpo_train.py` (branch `shreyas/mnd-quality`, latest 23c28f1) | built, CPU-tested; 36 CPU tests pass; 3-step stub dry run on H100 earlier | [M] ~71 s/step stub, KL ~8e-5, gate stopped the run as designed |
| Judge reward `judge_reward.py` + `digit_reward.py` | built; judge input uses real emission times, early-word charge, judge errors -> group dropped; digit reward NUMFIX-aware | [M] 21/21 + 17 digit tests |
| Gate: words 0.9-1.3, lost-half, empty/no-end, repeated trigrams, early EOS, paired chrF, per-corpus 0.85; adapter saved AFTER the gate, `REJECTED-` if it fails | built | [M] CPU tests |
| Audio gate `audio_gate.py`: Whisper on OUTPUT wav -> same digit score; paired text->audio flips, baseline-paired flips, number-normalised WER, empty/hallucinated-digit tripwires | built, run on SFT-1 as the known-bad control | [M] SFT-1 pad 2: text digits exact 34/48, audio 7/48, 27 text-right-audio-wrong, 0 reverse; pad 3: 31/48 vs 7/48, 24 |
| Ajitesh's trainer `modal_grpo_pilot.py` (1,904 lines) on the node | read in full, not run | [R] his metrics are unvalidated; config claimed (lr 5e-5, rank 64, 1 epoch, 4 minibatches, floors 3.2/2.2) differs from file defaults (2e-5, rank 16, 2 epochs, 1 minibatch, 3.4/2.4): live values unseen |
| Prompt pool (SFT-2) | NOT built; waits for freeze (04:30 IST); freeze may be ~10.5k rows if the 9.6k ClipsNtext Hindi audios do not arrive by ~01:00 | [R] Minhaj |
| H100 checks (loader parity, real-judge dry run, memory/step profile, judge audit, lr probe, pilot) | NONE run | register A/B |
| SFT baselines on the 401 (Claudius, 3 judges, failures/401 entity / intent lost / translation >= major / any): base 220/263/349/352, SFT-1 160/156/302/315, SFT75 170/149/269/295; LAAL 3.46/3.45/3.65 | the bar GRPO must beat | [R] Claudius |

## 3. The design (DECISIONS)
**D1 Policy.** LoRA on the temporal transformer + text_linear; depth transformer and Mimi frozen; loss on the TEXT stream only (matches Kyutai MFIA; keeps Bulbul-trained audio prosody; no new Bulbul rule). Reference = same model with the adapter off (no second model).
**D2 Start checkpoint = a flag** (`--root <root>`). SFT_FULL (Ajitesh r2 full-SFT, clean digits) is the shakedown start; SFT-2 is the target start. Swap = one flag. Decision after D19 on the 401 under the shipped PAD.
**D3 Sampling and log-prob transform (one transform everywhere).** Rollouts, old log-prob, ratio, KL reference and panel all apply the SAME PAD shift, temperature, top-k support; the sampled token is forced into the support; frames still non-finite are masked and counted (`dropped_frames`). V-K1 bias (replay vs live log-prob): mean abs 0.0033, p99 0.122, max 0.238, share > 0.05 = 1.6% [M], accepted as a research-pilot bound.
**D4 PAD value** is the shipped decode value, same in all four places and in the container. Control: report PAD 0 for the core tier. [Open fact: SFT-1 needs 3 to avoid never-ends; SFT_FULL at 3 gave +21 majors/100 (Ajitesh [R]); decided per start checkpoint by D19, not per model afterwards.]
**D5 Objective.** PPO-clip 0.2 surrogate on the text stream + k3 KL to the start (beta 0.02-0.04, see E4), grad clip 1.0. With one inner epoch the clip is inert (REINFORCE + KL); with stale rollouts the ratio matters. Group advantage = (R - mean) / max(sd, sd_floor 1.0), clipped +-5; groups with no spread skipped (min range 0.05), skipped share logged.
**D6 Credit assignment.** Outcome reward broadcast over the rollout's masked frames, plus (experiment E7) local per-frame blame on silence gaps and on the clause the judge marks wrong.
**D7 Reward (judge reward v2).** total = 4.0 * Q_meaning + exact-digit term - unflagged-digit penalty - rules - silence - latency (gated) + fluency (gated). Details in section 5.
**D8 Gate before every save**, free decode on a stratified clip set; failing adapters are saved as `REJECTED-`. Gates are **tripwires, not verdicts**: Sooraj's A/A noise floor (intent +-0.08, one seed change can offset intent by -0.106; Ajitesh's panel +-14 majors/100, +-0.3 s) means accept/stop on <= 20 clips reads noise. Verdicts need >= 150 sessions or >= 6 seeds and a same-seed baseline-vs-itself row.
**D9 Audio gate at every panel.** Whisper on output wav, same digit score as text, paired flips on a fixed digit slice (all >= 4-digit clips of the 401, ~40); stop if net flips <= -2, empty ASR, or WER rises > 0.02 over baseline. This is the guard for SFT-1's proven "text right, audio wrong".
**D10 Selection never uses the reward judge alone** (r11A step 275: reward up, Luna majors down; Ajitesh's earlier GRPO also selected on the reward judge, KD repo). Independent judges + phone tier + the 321 clips not in any panel.
**D11 Prompt pool** = golden-v2 ids inside the final SFT-2 freeze (so 0 extra hours), dev/test/groups excluded, ~65/35 IndicVoices/Vaani, chosen by **measured within-group spread** of SFT-2 rollouts (T-G31) plus hardness tags (digits, numbers, negation, entities, person dialogue, from Ajitesh's `build_grpo_prompt_pool.py`), per-clip telephony/noise augmentation profiles (clean / train_telephony / light_gain_noise) to close the phone gap; pool sha logged in FINAL_DATA_RECORD.md.
**D12 Packaging for G2**: adapter, per-step prompt ids, sampled texts, rewards, judge id/version, gate verdicts, shas.

## 4. Open choices (EXPERIMENTS, with the default until tested)
| ID | Choice | Options | Default now | Pass rule / how decided | Test |
|---|---|---|---|---|---|
| E1 | Normalisation | per-rollout 1/len (ours) / fixed constant C (`--norm-const`, Dr. GRPO, red team) / per-frame sum(w) (Ajitesh) | fixed C = mean masked frames per rollout, frozen at run start; KL weight 1 on every frame | Global scale is a no-op under Adam (French lab's A1 = A2 sweep [R]); only RELATIVE weights between rollouts/frames matter. A/B on the same 3 groups: gradient share of concise vs verbose rollout equal; chatter and silence drift on the panel | T-G23 |
| E2 | PAD weight | 1/1, 0.25 policy + 1.0 KL, 0.25/0.25 (`--pad-weight`, `--kl-pad-weight`) | 1/1 | length ratio 0.9-1.15, early-word count, early EOS, KL on silent vs spoken frames | T-G23 |
| E3 | LR and rank | lr {1e-5, 3e-5, 5e-5, 1e-4}, rank {16, 64} | probe lr {3e-5, 1e-4} at rank 16 first | KL > 1e-3 and clip fraction > 0 in 10 steps, gate passes (Ajitesh: 2e-5 gave KL ~1e-4, clipfrac ~0 [R]) | T-G14 |
| E4 | KL beta | 0, 0.02, 0.04 | 0.04 | KL curve; stop if KL > 0.05 or doubles in 10 steps | T-G30 |
| E5 | Start checkpoint | SFT_FULL / SFT-1 / SFT-2 | SFT_FULL shakedown, SFT-2 target | D19 on 401 under shipped PAD | T-G17 |
| E6 | Latency term | none / gated on 0 majors / ungated; weight set by hack margin (Parth: largest weight where a correct slow answer stays 0.20 above a fast hack) | linear, floored, gated on 0 majors | published RL win is latency: Hibiki-Zero Table 3 LAAL 4.5 -> 3.5, end offset 3.7 -> 3.0 [S]; SFT75 raised LAAL 0.2 s | AB-6, T-G28 |
| E7 | Per-frame local blame (silence gaps > 3 s, wrong clause) | off / on | off | A/B on active-group share and panel | AB-16 |
| E8 | Rollout/judge overlap | none / one-update-stale (Ajitesh, ~3x faster) | none | needs GPU parity test of old_lq stored at rollout time; only if T-G13 shows the judge wait dominates | T-G13 |
| E9 | Surrogate | PPO-clip / CISPO (keeps gradient on rare digit/entity tokens) / GSPO-token / DAPO clip-higher | PPO-clip | only after the first pilot reads out (freeze rule) | AB-12..14 |
| E10 | Process vs outcome advantage | outcome only / prefix checkpoints every 8 words with reward-to-go (Hibiki-Zero, B1) | outcome only | outcome-only is the control; process needs a judge call per prefix, buildable on golden ids (Anirudh word times) | AB-15 |
| E11 | WiSE-FT blend of the adapter toward the start | 0.5 / 0.75 / 1.0 | evaluate all | alpha 0.75 worked for SFT75: same entity gain, better chrF/latency [M] | D1 |
| E12 | Phone augmentation inside GRPO | on / off | on for train_telephony profile | phone tier of T-G19 (base phone 0.705 vs 0.972 non-phone [R Sooraj]) | T-G18 |
| E13 | Group size | 4 / 8 | 8 | skipped-group share < 30%; else add a second sampling temperature | AB-4 |

## 5. Reward spec v2
- **Q_meaning**: strict checklist judge (Gemma-4-31B w4a16, no-think), Hindi words + English pieces, no reference; critical types force a major: role, number, time, negation, condition, speech act, self-correction. Judge input uses Hibiki's REAL emission times; words before the first Hindi word are charged (0.5/word, cap 10); text sanitised.
- **Digit term**: exact spoken-digit match (NUMFIX spelled digits, time/percent/fraction do not merge, Devanagari numerals count). **Unflagged-wrong-digit penalty** (`--digit-miss-penalty`, from Ajitesh's full_v1 audit: a wrong account number ranked top because the judge did not flag it): subtract when digits are not exact and the judge raised nothing about digits; false number flags suppressed ONLY on digit-string points. [R] his claim 61/61 groups exact on top; to be re-scored by us (T-G29).
- **Rules** (hard floors, French lab): empty, never-ended (-5), early EOS, loops (3/4-gram), non-Latin script, meta words, length ratio floor 0.70, silence 0.25 * (gap - 3 s)^2. Health limits for gates: eos >= 0.95, early_eos <= 0.05, empty <= 0.02, loop <= 0.05, length ratio 0.7-1.4.
- **Latency**: linear, floored, only for rollouts with 0 majors: w * (max(LAAL, floor) - floor) + 0.5 * (max(FO, floor) - floor) (floors to be calibrated by hack margin, E6). Never rewards guessing early: group-z latency was rejected by Ajitesh because it rewards early commitment [R].
- **Fluency bonus** 0.3 * z, only with 0 majors.
- **Per-component group standardisation** (ideas B3, GDPO) logged as std per component; arm only if one component dominates.
- **Cheat suite R4**: n=784, one failure ("one real word repeated early", +0.0008) [M]. Judge attack set T-G15: truncated, scrambled, negation removed, number changed, clause dropped, fillers, verbosity, repetition, premature guess, safe-paraphrase bloat (+50% polite filler must not outscore the concise original); each damaged copy below its original on >= 90% of pairs; controls Salaar and 13 digits after 9 heard must be marked.
- **Known limits GRPO cannot fix**: errors shared by all 8 rollouts (zero advantage; NUMFIX SFT data is the fix), the judge splitting one digit string into several errors.

## 6. Runner merge plan (our `grpo_train.py` is the base; one script, start ckpt a flag)
| From Ajitesh's `modal_grpo_pilot.py` | Verdict | Status |
|---|---|---|
| Unflagged-wrong-digit penalty + digit-string classifier | PORTED, tested | 23c28f1 |
| PAD-weight options | PORTED as `--pad-weight`, `--kl-pad-weight` (default 1/1) | 23c28f1 |
| Same-transform old_lq/ref_lq at rollout time | equivalent already (support_of/sampling_logq); parity to confirm | T-G22 |
| One-update-stale rollout/judge overlap (45-57 s/step vs ~3 min) | NOT ported; needs GPU test | E8 |
| Local silence / clause per-frame penalties | NOT ported; A/B first | E7 |
| Resume (adapter + optimiser + pool pointer + RNG) | NOT ported; our runner lacks it | T-G26, next |
| Rank 64 / lr 5e-5 | goes to the lr probe | E3 |
| Panel: 80 clips (16 digit IV + 24 IV + 40 Vaani) every 20 steps, Whisper on output audio | idea kept; panel clips excluded from selection claims; digit slice widened to all ~40 | D9 |
| **Ours that his lacks**: gate before save with REJECTED adapters, paired chrF, early-word charge, judge-error skip, NaN-safe masks, early-EOS guard | kept | built |

## 7. Stages (input, output, gate)
| Stage | What | Gate to pass | Status |
|---|---|---|---|
| G0 | Choose start checkpoint | D19 on 401 under shipped PAD; digits OK in audio | open |
| G1 | Loader + adapter-off anchor | adapter off == start, greedy tokens identical on 3 clips | to do (H100 5 min, T-G1) |
| G2 | Prompt pool from SFT-2 freeze | `check_ids`, freeze-style check, hours <= 200, sha logged | waits for freeze |
| G3 | Rollouts (G=8, sampling) | greedy parity gate; empty/unfinished <= 25% | code done |
| G4 | Judge audit | T-G2/T-G15/T-G3/T-G21 pass (incl. flip direction int4 vs bf16: one-sided stricter flips < 5%) | to do (judge window) |
| G5 | Reward on a real group | per-rollout table; judge-picked beats greedy under an independent judge AND beats the judge-free self-agreement pick (base: 0.751 -> 0.810, oracle 0.905 [R Sooraj]) | to do (T-G4) |
| G6 | Update step | KL, grad norm finite; skipped groups logged | code done |
| G7 | Gate every 10 steps + audio panel every 20 | D8, D9 | code done / audio wiring pending |
| G8 | Selection | D10, section 0 "Done" | to do |
| G9 | Package | D12 | to do |

## 8. Experiment run order (by expected benefit per card-minute)
1. **CPU now / when the node returns**: restart autogate; T-G26 resume; T-G31 pool selector; T-G10 pool build; wire audio gate into the gate loop; port the 144-item attack set with the new variants.
2. **Judge window (10-15 min)**: T-G2, T-G15, T-G3+T-G21, V-X2 noise, T-G4 per-rollout table + judge-free control. If the audit fails, fix the reward before spending GPU hours.
3. **H100 gap 1 (~30 min, 12-15 GB)**: T-G1 loader parity (Mayookh), T-G8 real-judge 3-step dry run, T-G7 memory, T-G13 step-time split.
4. **H100 gap 2 (~40 min)**: T-G14 lr probe (10 steps x 2 lrs, SFT_FULL) + T-G23 normalisation A/B on the same groups.
5. **Pilot**: 60-200 steps on the start checkpoint, gate every 10, audio panel every 20, KL alarm.
6. **Selection**: 401 + 321 clips, 2 seeds, clean + phone, independent judges, blend sweep, then the SFT-2 swap (same command, `--root <SFT-2 root>`).
Everything on the H100 waits behind Minhaj's/Claudius's/Mayookh's claims; I claim through the queue.

## 9. Risks and silent-lie guards
1. **Judge hacking / selection by the reward judge**: attack set, independent judges, panel clips excluded from claims, same-seed A/A rows.
2. **Text-right / audio-wrong**: audio gate, digit slice, Whisper-normalised WER.
3. **Latency bought with silence, truncation or early guessing**: floors, gate on 0 majors, early-word charge, early-EOS guard, silence term.
4. **Chatter / PAD-vs-word drift** (red team): KL weight 1 by default, length ratio, early words, KL per frame type.
5. **Zero-spread groups on memorised prompts**: pool chosen by measured spread; skipped share logged; KL repo found 2,964/2,999 clips already in earlier training data [R].
6. **int4 judge one-sidedly stricter** (Sooraj: 0.74 agreement, 382 flips 1->0 vs 3 flips 0->1 for a different model [R]): check flip direction.
7. **Phone gap**: base phone intent 0.705 vs 0.972 non-phone [R Sooraj]; phone tier in the ship gate, telephony augmentation in the pool.
8. **Gate noise**: tripwire rule (D8).
9. **Infra**: holder cancelled at 16:31Z by the disk watchdog (team dir 485-489 GB); adapters only; resume mandatory; back up before long runs.
10. **G2/G3 paperwork and Q-G2**.

## 10. Research ledger (what we read and what we took)
Searched: main repo (ideas.md, PLAN, IDEAS_AND_TESTS, TEST_PLAN_ALL, DECISIONS, WORKLOG, service docs), `sarvam-shared-docs/ps/PS.md`, hub (20 Nov - 2 Dec), every local repo and branch for RL terms, 12 of the 14 previously uncloned org repos (`meva` and `part-a-split-evidence` clone failed twice, unscanned), GitHub issues/PRs mentioning GRPO/reward (`PartB_Model_Driven` 5, `part-b-metrics` 1, `dataset-evaluation` 1 for "grpo"; read earlier for PartB_Model_Driven only). Not read line by line: research archive dump, `IDEA_CATALOGUE.md`, raw results, PDFs (we rely on `ideas.md`'s verified-source table).
| Source | Took | Dropped / parked |
|---|---|---|
| Hibiki-Zero 2602.11072 | GRPO on a sentence-aligned base; process reward every 8 words; latency win (LAAL 4.5 -> 3.5 Italian); SFT alone raised latency | its lr 2e-7 / text weight 100 (full-FT values); no KL (we keep KL) |
| Kyutai MFIA 2606.11167 | text-token-only ratio, G=16, beta .01, LoRA | 32 H100 scale |
| MO-GRPO, HPO, WALAR, Seed LiveInterpret | per-component standardisation; quality-gated latency; guards (omission, never-ended); duration-only reward dropped content (BLEURT 56.4 -> 48.3); two-stage curriculum | |
| NaturalFlow, CPO | quintile guard; pairs reuse rollouts | CPO/DPO parked |
| French lab `testing_training_rl_lora` `rl-driver` (arms A1-A6, floors, health, lr pilot 100 updates, screening 300 updates, resumable) | hard floors + health limits; Adam scale no-op insight; reward judge must not be the evaluator | CISPO/GSPO/DAPO arms parked (E9); tested only on tiny models / French |
| `swan` joint reward | gate on min(meaning, entities, intent); dense step blame; lucky-guess risk; student judge | parked (E7, AB-17) |
| `Parth_Tomar` plan | latency weight calibrated by hack margin | |
| `dataset-evaluation` GRPO reward probes | corruption variants for T-G15; no independent gold caveat | |
| `Translation-Dump` part_b | counterfactual twin groups; COMET fails as a number gate | twin groups parked (AB-18) |
| Sooraj (KD repo, hub) | headroom (intent 0.751, oracle 0.905, self-agreement 0.810); A/A noise floor; int4 judge flip direction; phone gap; gate margins | KD pilots null (eval noise), not an argument against GRPO |
| Ajitesh's trainer + hub reports | digit-ranking fixes, PAD-in-4-places, stale overlap, panel with Whisper, per-component latency lesson | his metrics unvalidated; config unseen; panel overlaps selection set |
| Red team (mayookh-neon-adversarial) | 12 findings (see register), T-G19, T-G23 fixed-C and KL-on-PAD, #7 audio gate, #9 attacks | |

## 11. Open questions
- **Q-G2** (organisers via Minhaj): own-sample RL legality and the RL pair-manifest format (propose per-step prompt id, sampled text, reward, judge id; no supervised target audio). Unanswered.
- **Q-G3**: GRPO prompts must lie inside the final Part A revision, union with SFT rows <= 200 h; freeze may shrink to ~10.5k rows.
- **Q-G4**: start checkpoint (E5). **Q-G5**: PAD 2 vs 3 (D4). **Q-G6**: who owns the 321-clip held-out slice and phone tier (Sooraj proposed T-G19 plan).

## Log
- 3 Dec 04:50 IST: see `SFT_GRPO_MASTER_PLAN.md`. New facts: held-out 321 re-derivation shows GRPO120 on SFT_FULL beats SFT_FULL (entity -0.072/clip CI excludes 0, LAAL -0.52 s, end offset -0.46 s); Fourier ASR digits 38/40/38/37 of 48; SFT-1 weights lost; Ajitesh back on the joint task (user, 3 Dec).
- 2 Dec 17:30Z: rewritten as v2 (this file) after the register reached sections A-I, the red-team, Sooraj and Ajitesh reviews, the French-lab/swan/Parth/dataset-evaluation/KD/Translation-Dump scan, and the ports in 23c28f1. v1 (18:00 IST draft) is in git history.

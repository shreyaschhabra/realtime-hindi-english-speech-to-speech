# Text-only temporal adaptation pilot

The default Pilot A uses the frozen 1411-row r11A population and the `r11a`
content schedule: each English chunk follows its exact Hindi word boundary by
at least 0.5 seconds; SentencePiece tokens occupy consecutive 12.5 Hz frames;
collisions serialize. No inferred Hindi timestamps or target truncation.
The alternative `aligned-v0` schedule uses measured English word offsets and
requires a separately frozen population that passes its 10% conversion-drop
limit. It is an experimental input track, not an interchangeable Pilot A input.

The explicit numerical prerequisite is a two-clip fp32 TEXT test on
`agriculture_livestock-006-03` and `agriculture_livestock-006-05-alt`, in that
order. TEXT raw/PAD2 maximum absolute selected-log-probability differences must
be finite and at most 0.05; TF32 is disabled. Reconstruction, live-repeat,
precision and checkpoint identities must agree. Original all-channel results
retain their separate meaning. Following numerical PASS, real-checkpoint
input controls remove the end marker, move it one frame late and shift the
whole input one frame. Each must produce finite maximum TEXT change strictly
greater than 0.5 on both clips. Authored CPU fixtures establish implementation
behavior; they do not establish real-checkpoint PASS.

The command below prints the full sequence by default. `--execute` requires
all input identities and prerequisites before any training; use only on a
currently claimed, entirely free GPU. The program refuses existing holders
and never signals them. Supply explicit pilot steps and capacity from the
experiment plan. `--eval-targets` and `--eval-schedule` declare heldout reference
timing independently; they do not change the optimizer population.

```sh
python -m tools.mnd_sft.sequence \
  --root "$ROOT" --out "$OUT" --r11a-targets "$PILOT_TARGETS" \
  --schedule r11a --smoke-ids "$SMOKE_IDS" --pilot-ids "$PILOT_IDS" \
  --eval-ids "$EVAL_IDS" --eval-targets "$EVAL_TARGETS" \
  --eval-schedule "$EVAL_SCHEDULE" --eval-population heldout-train \
  --pilot-steps "$PILOT_STEPS" --claim-gib "$CLAIM_GIB"
```

Sequence order: numerical prerequisite, real input controls, 100-step smoke,
separate matched and shuffled-target training, common base/matched/shuffled
heldout evaluation, then a CPU decision screen. Shuffling uses a fixed seeded
cycle and moves donor English text together with its schedule while keeping
recipient Hindi audio. This is not uniform sampling over all derangements.
Whole group exclusions are checked; adapter optimizer populations are recorded.
Saved optimizer/adapters, random states, row order and cursor support exact
resume under unchanged sources, inputs and settings. Finite loss/gradient,
memory and disk checks stop failure. A configured loss-rise check compares a
window against a single-row starting observation; it is an operational guard,
not a population trend estimate. The disk floor is decimal 15 GB.

The decision screen requires paired group-bootstrap nonPAD NLL improvement
against both base and shuffled control and no observed worsening in empty or
missing-end rates. Retention, character similarity, length, repetition and
first/last offsets add explicit operational quality checks. Retention uncertainty
is reported. Quality cutoffs and bootstrap screens require empirical review;
they are not independently validated practical-effect thresholds. Missing or
nonfinite required fields stop the decision. No decision automatically scales
training. Silence audio-code targets are explicit metadata, not real output
speech supervision. Saved-adapter interpolation tests cover dense delta versus
factor scaling; they do not establish real-model generation quality.

For aligned-v0, additionally supply `--population-report` and
`--heldout-exclusions`, selecting `--schedule aligned-v0`. Failed conversion,
unverified aggregate timestamp identity, changed frozen targets/IDs/split or
manifest, and incomplete heldout exclusions reject execution. Candidate files
from a failed census are diagnostic only. Negative-contraction equivalences
must be fixed explicitly from the timestamp source before conversion; no fuzzy
matching or sequence-alignment rescue is permitted. `diff_words.py` uses word
differences descriptively and never repairs targets. `prepare_aligned.py`
records file identities, exclusions, first-failure drop reasons, population
composition and timing spill. A punctuation-only-token regression ensures
punctuation removal leaves no spurious leading or trailing whitespace.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
  python -m unittest discover -s tools/mnd_sft -t . -q
```

## Training-only launch

`--training-only` stops after matched and shuffled training. It produces no
quality decision. Independent 401-row two-reference decoding is a separate
subsequent stage. All 881 heldout group exclusions are required even though
only 814 rows have usable r11A evaluation targets. The 221 smoke IDs are a
seed-1773 sample within the 1411 retained pilot IDs; `prepare_pilot_a.py`
freezes these populations and their hashes. Supply `--heldout-exclusions`.

Before each phase, the entire team directory must have at least decimal
15 GB remaining under its decimal 500 GB quota; filesystem free space must
also meet the floor. The team quota uses allocated bytes from `du -s -B1`.
Training records fp32 gate precision separately from bf16 training precision.

On 30 November 2026, 44 CPU tests passed. Concrete CPU population/target/audio
checks passed for smoke 221, pilot 1411 and eval 814 with all 881 exclusions.
The measured team usage was 483306049536 bytes: 16693950464 bytes remaining,
only 1693950464 bytes above the required floor. Runtime rechecks are mandatory.
Pilot 100 steps per arm is a provisional operational budget, not a convergence
claim. Total training is 300 optimizer steps including the 100-step smoke;
estimate duration as measured seconds per step times 300, plus gates, input
preparation and saves. Real-model timing and quality remain unmeasured.

`--resume` with the identical command, sources, inputs and output directory
restores training state and validates completed stages. A partial diagnostic
or evaluation stage needs fresh output; it is not silently overwritten.

## Separate independent quality stage

`decode_quality` reads exactly the frozen 401 dev-real clips and both independent
reference populations without timed targets. It decodes BASE and the matched
adapter with the common greedy PAD-2 generator, bf16, then reports retention,
chrF, length, repetition and content offsets, both per reference and averaged.
Paired group-bootstrap marginal 95% intervals use 4000 draws and seed 0.
The provisional chrF lower-bound >=0 and repetition upper-bound <=0 checks
have no multiplicity adjustment or established practical-effect margin.
Empty outputs score zero retention, count outside length range and are excluded
from offset pairs with explicit denominators; empty/no-end worsening is flagged.
These screens do not authorize adoption or replace heldout teacher-agreement NLL.

Run this later package from its own source export, passing `--training-source`
as the ORIGINAL immutable `pilot-a-d1ede15` source export. It verifies that
export against the training gate and checks unchanged decode dependencies;
only the metric module and authored tests may differ. It validates matched
adapter source/gate/split/optimizer identities. The training source is never
updated to add this stage. Without `--execute`, only CPU preflight runs.
Existing final/progress outputs refuse overwrite; partial decode needs fresh
output. No real checkpoint quality or runtime has been established by CPU tests.

### Policy v2 after observed fail (pending owner approval to execute)

The original two late-marker controls failed and remain failures. New controls receipts explicitly retain their original v1 status and late-marker values. V2 requires unchanged >0.5 finite removal and whole-input-shift detection on both original clips; late1 remains reported. Numerical fp32 TEXT tolerance stays 0.05. V2 additionally asserts, on every smoke/matched/shuffled/scoring row, bit-identical full codes against a separately constructed decoding-path input, with exactly one marker frame across all codebooks. A full population pass runs before each training arm, stores per-row assertion receipts in metadata, and includes rows not visited within 100 optimizer steps; this adds unmeasured codec time. Different schedule lengths fail; no truncation or padding exception. Decoding also checks one all-codebook marker. The assertion has authored CPU tests; real-checkpoint validation remains pending.

Fresh sequence output is required. `--reuse-fp32 PATH` reuses only a numerical PASS with identical complete source hashes and verified capture artifact hashes. Otherwise source mismatch explicitly reruns fp32. This revision changes source hashes, so the existing d1ede15 numerical receipt cannot be reused. Do not modify its receipts or call the old policy passed.

The chrF check now rejects only an interval entirely below zero; repetition rejects only an interval entirely above zero. Straddling-zero tests pass. This is a damage screen, not evidence of noninferiority. Disk measurement errors, including unreadable entries, fail with an explicit incomplete-census reason. The independent 401-row stage was delivered separately hours after initial preparation; its real-checkpoint duration remains unmeasured and is additional to training. It must not be represented as fitting the original two-hour target.

### Constrained control and noise guard revision

The shuffled arm now uses seed 1773 maximum bipartite matching, excluding self
assignments and donor target extents beyond each recipient's unchanged duration
plus 10 seconds. All donors are used once; infeasibility reports unmatched counts
and IDs, never drops rows. It is not a uniform random derangement; the length
constraint changes the control population's pairing distribution. Complete per-row
donor/required/available frame receipts and canonical SHA are frozen before input
encoding at `OUT_PARENT/ARM-target-mapping.json`, checked on resume, and included
in training metadata. Actual tokenizer, observed EOS profile and LM delays define
extents; changing any may change feasibility and the mapping hash.

Loss policy `first-window-vs-recent-mean-two-se-v2` excludes the single-row step-0
loss. First 20 optimizer losses calibrate mean and sample SD. From step 40, each
latest 20-step mean is compared with frozen first-window mean plus
`2 * first_window_sd * sqrt(2/20)` (plus any explicit rise-percent margin).
This is a sustained-window operational screen; overlapping checks, correlated
batches, and changing model weights mean no IID or sequential error guarantee.
Nonfinite losses/gradients still fail immediately. A finite catastrophic rise
inside calibration is not covered by this trend screen; no such threshold is
claimed. Fresh output and fresh training required; exact resume contracts now
include the loss-policy name. Old stopped evidence is unchanged.

CPU receipt: `rias-mapping-guard.mWoWRB/tests.log`: 56 tests PASS, 1.361 seconds.
`preflight-mapping-guard.json`: 1411/1411 mapped, zero fixed points or extent
failures, unchanged smoke 221/221 fit. Frozen mapping canonical SHA:
`79edba2bd42e864e5fe806d1895c63cda4278b25993a021aa0140a5ecd728923`.
Observed smoke steps 1–19: mean 1.7156054954, sample SD 0.1466809432,
min 1.4367157519, max 1.9374450892; step-0 single-row 1.2354865074.
V2 would still be calibrating; no evidence about unobserved step 40.
Source changes invalidate old numerical/control receipt reuse unless complete
source and artifact hashes agree; expect both stages to rerun. No GPU validation
of this revision has occurred.

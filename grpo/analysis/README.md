# Base vs final on one ruler (dev-real 401)
`ruler_chain.sh` (node, under `mnd_shreyas/report_ruler/`): live-engine parity on 16 clips (`service/parity_ruler.py`), then base and
SFT75 decoded like SFT_FULL / +GRPO120 (pb_decode, batch 32, greedy, PAD 2, 10 s tail), audio metrics, Fourier-2B on the 48 digit
clips (also SFT-1), entity and intent judges. `ruler_table.py` prints the paired table (bootstrap 4,000), per corpus and per entity
class. `fourier_digits.py` scores digit strings in text against audio. Eval-only use of Fourier-2B.
Caveats to carry into any quoted number: one greedy decode; entity judge is the same family as the RL reward judge; the judge
extracts the entity list separately per arm; dev-real has only 2 self-correction and 1 lakh/crore clips (not measurable here).

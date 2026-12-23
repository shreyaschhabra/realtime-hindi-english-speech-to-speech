"""Fourier-2B on the digit clips of the arms that have no transcript yet (eval-only ASR). Chunking as in study_ui/base_fourier.py."""
import json, os, sys
import numpy as np, torch
T='/workspace/team'; M=T+'/mnd_shreyas'
sys.path.insert(0, T+'/study_ui'); sys.path.insert(0, M+'/audiogate')
from hf_asr_lib import load, SR
import digit_reward as dr
from transformers import AutoModelForMultimodalLM, AutoProcessor
MID, REV = "oruk/oruk-fourier-2b", "8c2a8871f1304aa2f634da4fb95e24438c4945b9"
man={r['id']:r for r in json.load(open(T+'/ajitesh_hibiki_sft_20261201/eval_r2_dev401/manifest.json'))}
sel={i for i,r in man.items() if dr.hindi_runs(r['hindi'].split(),4)}
proc = AutoProcessor.from_pretrained(MID, revision=REV)
model = AutoModelForMultimodalLM.from_pretrained(MID, revision=REV, dtype=torch.bfloat16).cuda().eval()
def one(a):
    inp = proc.apply_transcription_request(audio=a, language="en", return_tensors="pt").to("cuda", torch.bfloat16)
    with torch.inference_mode():
        o = model.generate(**inp, max_new_tokens=512)
    return proc.decode(o[:, inp["input_ids"].shape[1]:], return_format="transcription_only")[0].strip()
def bounds(y):
    dur = len(y) / SR; b, s = [0.0], 0.0
    while dur - s > 28.0:
        lo, hi, w = int((s + 20) * SR), int((s + 28) * SR), int(0.4 * SR)
        e = np.convolve(y[lo:hi] ** 2, np.ones(w), "valid")
        s = (lo + int(np.argmin(e)) + w // 2) / SR; b.append(s)
    return b + [dur]
R=M+'/report_ruler/dev401'
ARMS=[('sft1', M+'/evalpar/results_sft1.jsonl', M+'/evalpar'), ('base_b32', R+'/results_base.jsonl', R), ('sft75', R+'/results_sft75.jsonl', R)]
out = M+'/report_ruler/fourier_digits.jsonl'
done = {json.loads(l)['sample_id'] for l in open(out)} if os.path.exists(out) else set()
with open(out, 'a') as f:
    for arm, res, root in ARMS:
        for r in map(json.loads, open(res)):
            sid = r['id'] + '#' + arm
            if r['id'] not in sel or sid in done: continue
            wav = r['wav_file'] if r['wav_file'].startswith('/') else os.path.join(root, r['wav_file'])
            y = load(wav); b = bounds(y)
            parts = [one(y[int(s*SR):int(e*SR)]) for s, e in zip(b[:-1], b[1:]) if e - s >= 0.3]
            f.write(json.dumps({'sample_id': sid, 'transcript': ' '.join(p for p in parts if p)}, ensure_ascii=False) + '\n'); f.flush()
        print('done', arm, flush=True)
print('FOURIER_DIGITS_DONE', flush=True)

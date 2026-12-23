"""Digit-string exactness in text vs audio (Fourier-2B transcripts), same code for every arm. CPU."""
import json, sys, os
T='/workspace/team'; M=T+'/mnd_shreyas'
sys.path.insert(0, M+'/audiogate'); import audio_gate as ag, digit_reward as dr
man={r['id']:r for r in json.load(open(T+'/ajitesh_hibiki_sft_20261201/eval_r2_dev401/manifest.json'))}
sel={i for i,r in man.items() if dr.hindi_runs(r['hindi'].split(),4)}
def jl(p): return [json.loads(l) for l in open(p) if l.strip()]
def one(name, fourier, results=None):
    if not os.path.exists(fourier): print(f"{name:34s} no Fourier file yet"); return
    asr={r['sample_id'].split('#')[0]:r for r in jl(fourier) if r['sample_id'].split('#')[-1]==name.split()[0]}
    text={r['id']:r['text'] for r in jl(results)} if results else {i:r.get('text') for i,r in asr.items()}
    rows=[{'id':i,'hindi_words':man[i]['hindi'].split(),'text':text.get(i) or '','asr':asr[i]['transcript']} for i in sorted(sel) if i in asr]
    if len(rows)!=len(sel): print(f"{name:34s} only {len(rows)} of {len(sel)} digit clips"); return
    r=ag.audio_report(rows)
    print(f"{name:34s} clips {r['digit_clips']} text_exact {r['text_exact']} audio_exact {r['audio_exact']} text-right-audio-wrong {len(r['text_right_audio_wrong'])}")
print('digit clips', len(sel))
P=T+'/pbeval_runs'; R=M+'/report_ruler/dev401'
one('base (batch-1)', T+'/study_ui/base401/fourier.jsonl', M+'/evalpar/results_base.jsonl')
one('sftfull (B32)', P+'/dev401/fourier/fourier.jsonl', P+'/dev401/results_sftfull.jsonl')
one('grpo40 (B32)', P+'/dev401/fourier/fourier.jsonl', P+'/dev401/results_grpo40.jsonl')
one('grpo100 (B32)', P+'/dev401_grpo100/fourier/fourier.jsonl', P+'/dev401_grpo100/results_grpo100.jsonl')
one('grpo120 (B32)', P+'/dev401_grpo120/fourier/fourier.jsonl', P+'/dev401_grpo120/results_grpo120.jsonl')
F=M+'/report_ruler/fourier_digits.jsonl'
one('sft1 (batch-1)', F, M+'/evalpar/results_sft1.jsonl')
one('base_b32 (B32)', F, R+'/results_base.jsonl')
one('sft75 (B32)', F, R+'/results_sft75.jsonl')

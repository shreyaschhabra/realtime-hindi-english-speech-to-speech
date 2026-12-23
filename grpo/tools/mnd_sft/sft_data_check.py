"""Read-only checks of Ajitesh's SFT training rows: label timing, causal gap, audio energy at word spans, Whisper timing."""
import json, random, re, sys, difflib, statistics as st
import numpy as np
try:
    import soundfile as sf
except ImportError:
    sf=None
B='/workspace/team'
A=B+'/ajitesh_hibiki_sft_20261201'
OUT=B+'/mnd_shreyas/sftcheck'
part=sys.argv[1]
def q(a):
    a=sorted(a); n=len(a); return {'n':n,'p10':round(a[int(n*.1)],3),'p50':round(a[n//2],3),'p90':round(a[int(n*.9)],3),'p99':round(a[min(n-1,int(n*.99))],3),'max':round(a[-1],3)}
plans={}
for l in open(A+'/pairs_v3/train_pair_plans.jsonl'):
    r=json.loads(l); plans[r['id']]=r
rows=[json.loads(l) for l in open(A+'/scheduled_train_v3/joint_train.jsonl')]
if part=='labels':
    import sentencepiece as spm
    tok=spm.SentencePieceProcessor(model_file=B+'/mnd/ckpt/_upstream/tokenizer.model')
    words=delayed=0; dl=[]; over=0; ov=[]; gaps=[]; neg=under05=0; lags_first=[]; lags_last=[]; chunks=0; bad=0; ex=[]
    for x in rows:
        cursor=0
        for w in x['target_words']:
            s0=w['start_sample']//1920; e=(w['end_sample']-1)//1920
            k=len(tok.encode(w['text'].strip()))
            f=max(cursor,s0); words+=1
            if x['text_ids'][f:f+k]!=tok.encode(w['text'].strip()): bad+=1
            if f>s0:
                delayed+=1; dl.append((f-s0)*0.08)
                if (f-s0)*0.08>=1 and len(ex)<6: ex.append((x['id'],w['text'],round(w['start_sample']/24000,2),round(f*0.08,2)))
            end=f+k-1
            if end>e: over+=1; ov.append((end-e)*0.08)
            cursor=f+k
        p=plans[x['id']]
        sl=p['audio_slices']; chunks+=len(sl)
        for c in sl:
            g=c['target_audio_samples'][0]/24000-c['source_available_s']
            gaps.append(g); neg+=g<0; under05+=g<0.499
        if sl:
            lags_first.append(sl[0]['target_audio_samples'][0]/24000-sl[0]['source_available_s'])
            lags_last.append(sl[-1]['target_audio_samples'][0]/24000-sl[-1]['source_available_s'])
    out={'words':words,'label_tokens_mismatch':bad,'text_start_later_than_audio_word_share':round(delayed/words,4),'delay_s':q(dl) if dl else None,
         'delay_examples_ge_1s':ex,'text_tokens_run_past_spoken_word_share':round(over/words,4),'overrun_s':q(ov) if ov else None,
         'chunks':chunks,'chunk_start_minus_hindi_heard_s':q(gaps),'chunks_before_hindi_heard':neg,'chunks_under_0.5s':under05,
         'lag_first_chunk_s':q(lags_first),'lag_last_chunk_s':q(lags_last)}
    json.dump(out,open(OUT+'/labels.json','w'),indent=1); print(json.dumps(out,indent=1))
if part=='energy':
    random.Random(1773).shuffle(rows); res=[]; tot=silent=0; outside_frames=speech_frames=0; examples=[]
    for x in rows[:400]:
        a,sr=sf.read(x['scheduled_audio'],dtype='float32')
        if a.ndim>1: a=a.mean(1)
        rms=[float(np.sqrt(np.mean(a[w['start_sample']:w['end_sample']]**2)+1e-12)) for w in x['target_words']]
        med=np.median(rms)
        for w,r in zip(x['target_words'],rms):
            tot+=1
            if r<0.1*med:
                silent+=1
                if len(examples)<8: examples.append((x['id'],w['text'],round(w['start_sample']/24000,2),round(r/med,3)))
        mask=np.zeros(len(a),bool)
        for w in x['target_words']: mask[max(0,w['start_sample']-1440):w['end_sample']+1440]=True
        hop=480
        for i in range(0,len(a)-hop,hop):
            fr=a[i:i+hop]; r=np.sqrt(np.mean(fr**2))
            if r>0.3*med:
                speech_frames+=1
                if not mask[i:i+hop].any(): outside_frames+=1
    out={'rows':400,'words':tot,'near_silent_word_share':round(silent/tot,4),'examples':examples,
         'loud_20ms_frames':speech_frames,'loud_frames_outside_any_word(+-60ms)_share':round(outside_frames/max(1,speech_frames),4)}
    json.dump(out,open(OUT+'/energy.json','w'),indent=1); print(json.dumps(out,indent=1))
if part=='whisper':
    from faster_whisper import WhisperModel
    m=WhisperModel(B+'/mnd/hf_cache/models--Systran--faster-whisper-large-v3/snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478',device='cpu',compute_type='int8',cpu_threads=12)
    random.Random(7).shuffle(rows); diffs=[]; matched=total=0; worst=[]
    norm=lambda s: re.sub(r"[^a-z0-9']","",s.lower())
    for x in rows[:30]:
        segs,_=m.transcribe(x['scheduled_audio'],language='en',beam_size=1,temperature=0,word_timestamps=True,vad_filter=False)
        ww=[(norm(w.word),w.start) for s in segs for w in s.words]
        tw=[(norm(w['text']),w['start_sample']/24000) for w in x['target_words']]
        sm=difflib.SequenceMatcher(a=[t for t,_ in tw],b=[t for t,_ in ww],autojunk=False)
        total+=len(tw)
        for blk in sm.get_matching_blocks():
            for k in range(blk.size):
                d=ww[blk.b+k][1]-tw[blk.a+k][1]; diffs.append(d); matched+=1
                if abs(d)>0.5: worst.append((x['id'],tw[blk.a+k][0],round(tw[blk.a+k][1],2),round(ww[blk.b+k][1],2)))
        print(x['id'],len(tw),flush=True)
    ad=[abs(d) for d in diffs]
    out={'rows':30,'target_words':total,'matched_by_whisper':matched,'abs_start_diff_s':q(ad),'share_over_0.2s':round(sum(a>0.2 for a in ad)/len(ad),4),
         'share_over_0.5s':round(sum(a>0.5 for a in ad)/len(ad),4),'examples_over_0.5s':worst[:12]}
    json.dump(out,open(OUT+'/whisper.json','w'),indent=1); print(json.dumps(out,indent=1))
if part=='flagged':
    train={x['id'] for x in rows}
    fl=[json.loads(l) for l in open(B+'/entity_bakeoff/r11a_judges_halfA/flagged_clips.jsonl')]
    fl=[f for f in fl if f['id'] in train]
    from collections import Counter
    c=Counter(('entity' if f['entity_errors'] else '')+('+invented' if f.get('invented') else '')+('+intent' if (f.get('p_intent') is not None and f['p_intent']<0.5) else '') for f in fl)
    print('flagged in train',len(fl),dict(c))
    random.Random(3).shuffle(fl)
    for f in fl[:8]:
        print(json.dumps({k:f[k] for k in ('id','hindi','english','entity_errors','invented','p_intent')},ensure_ascii=False)[:1200]); print()

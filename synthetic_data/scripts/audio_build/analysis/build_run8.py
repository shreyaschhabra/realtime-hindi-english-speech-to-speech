import os, sys, json, csv, glob, re, collections, statistics as st
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
sys.path.insert(0,"~/Synthetic-Data-Generation-clone/src"); sys.path.insert(0,"~/Synthetic-Data-Generation-clone/scripts/single_model")
from sdg.voices import pick_voice, load_voice_map
from similarity_record import four_grams, MODEL
from sentence_transformers import SentenceTransformer
B="~/Desktop/luna_haiku_scoring/combined"; T="~/Desktop/tts_audio"; OUT=f"{T}/run8"
K=("intent","meaning","entities","entailment","naturalness"); COS=0.96; RATIO=0.947
os.makedirs(OUT,exist_ok=True)
key={r["blind_id"]:r for r in csv.DictReader(open(f"{B}/PRIVATE_key_do_not_show_haiku.csv",encoding="utf-8"))}
rec={}
for l in open(f"{B}/records.jsonl",encoding="utf-8"):
    x=json.loads(l); rec[x["script_id"]]=x
done={r["blind_id"] for r in csv.DictReader(open(f"{B}/audio_generated_ids.csv",encoding="utf-8"))}
for rn in ("run2_final_v2","run3","run4","run5","run6_exclude","run7"): done|={r["blind_id"] for r in csv.DictReader(open(f"{T}/{rn}/selection_manifest.csv",encoding="utf-8"))}
assert len(done)==8042+1592, len(done)
used_ids=set()
for p in ("submission_synthetic","submission_synthetic_run3","submission_synthetic_run7"):
    used_ids|={json.loads(l)["id"] for l in open(f"~/Desktop/{p}/manifest.jsonl",encoding="utf-8") if l.strip()}
assert len(used_ids)==9634
def load(d):
    R={}
    for f in glob.glob(f"{B}/{d}/batch_*.jsonl"):
        try:
            for l in open(f,encoding="utf-8"):
                if l.strip():
                    r=json.loads(l)
                    if r["id"] in key and all(isinstance(r.get(k),(int,float)) and 0<=r[k]<=10 for k in K): r["group"]=d; R[r["id"]]=r
        except Exception: pass
    return R
S={**load("results_haiku"),**load("results_grok")}
ov=lambda r: st.mean(r[k] for k in K); rank=lambda b:(-ov(S[b]),-S[b]["meaning"],-S[b]["entities"],b)
mb=lambda b: key[b]["source_writer"]=="muse" and key[b]["old_label"]=="bad"
est=lambda b: float(key[b]["est_s_at_2.6wps"])*RATIO/3600
cand=sorted([b for b,r in S.items() if b not in done and key[b]["source_writer"] in ("haiku","luna") and all(r[k]>=6.5 for k in K)],key=rank)
print("Haiku + Luna clips, not rendered, all five >= 6.5:",len(cand),"(%.2f h)"%sum(est(b) for b in cand))
model=SentenceTransformer(MODEL)
items=[dict(id=b,dom=rec[b]["domain"],grp=rec[b]["slot"].get("variant_group_id"),text=rec[b]["views"]["sim_text"],kind="cand") for b in cand]
for b in sorted(done): items.append(dict(id=b,dom=rec[b]["domain"],grp=rec[b]["slot"].get("variant_group_id"),text=rec[b]["views"]["sim_text"],kind="deliv"))
E_=model.encode([i["text"] for i in items],normalize_embeddings=True,batch_size=64,show_progress_bar=False); gr=[four_grams(i["text"]) for i in items]
bydom=collections.defaultdict(list)
for n,i in enumerate(items): bydom[i["dom"]].append(n)
dmax={}       # candidate -> highest cosine to a delivered clip that also shares a 4-word run
cmax=collections.defaultdict(dict)
for d,idx in bydom.items():
    M=E_[idx]@E_[idx].T
    for a in range(len(idx)):
        for b in range(a+1,len(idx)):
            ia,ib=idx[a],idx[b]; A,Bb=items[ia],items[ib]
            if A["kind"]=="deliv" and Bb["kind"]=="deliv": continue
            if A["grp"] and A["grp"]==Bb["grp"]: continue
            c=float(M[a,b])
            if c<0.93 or not (gr[ia]&gr[ib]): continue
            if A["kind"]=="cand" and Bb["kind"]=="cand": cmax[A["id"]][Bb["id"]]=c; cmax[Bb["id"]][A["id"]]=c
            else:
                cnd=(A if A["kind"]=="cand" else Bb)["id"]; dmax[cnd]=max(dmax.get(cnd,0),c)
band=[b for b in cand if 0.95<=dmax.get(b,0)<0.96]
below=[b for b in cand if dmax.get(b,0)<0.95]
above=[b for b in cand if dmax.get(b,0)>=0.96]
print("max cosine to a delivered clip: below 0.95: %d | in the 0.95-0.96 band: %d | 0.96 or more (stay blocked): %d"%(len(below),len(band),len(above)))
chosen=[]; cs=set()
for b in cand:
    if dmax.get(b,0)>=COS: continue
    if any(c>=COS and o in cs for o,c in cmax[b].items()): continue
    chosen.append(b); cs.add(b)
inband=[b for b in chosen if 0.95<=dmax.get(b,0)<0.96]
print("SELECTED: %d clips = %.2f real h | newly admitted from the 0.95-0.96 band: %d (%.2f h) | already below 0.95: %d (%.2f h)"%(len(chosen),sum(est(b) for b in chosen),len(inband),sum(est(b) for b in inband),len(chosen)-len(inband),sum(est(b) for b in chosen if b not in inband)))
slots_deliv={key[b]["orig_script_id"] for b in done}
print("  in slots with nothing rendered yet: %d | extra versions of rendered slots: %d | mean overall %.2f min %.2f"%(sum(key[b]['orig_script_id'] not in slots_deliv for b in chosen),sum(key[b]['orig_script_id'] in slots_deliv for b in chosen),st.mean(ov(S[b]) for b in chosen),min(ov(S[b]) for b in chosen)))
sg=collections.Counter(key[b]["orig_script_id"] for b in chosen); print("  clips per slot among selected:",dict(sorted(collections.Counter(sg.values()).items())),"| scenario cards:",len({rec[b]['slot']['scenario_id'] for b in chosen}))
vm=load_voice_map(f"{T}/run1/voice_map.json"); TAG=re.compile(r"<[^>]+>")
OFFICIAL={"<argh>","<breath>","<heavy breath>","<exhales>","<cackle>","<cheer>","<chuckle>","<chuckles>","<cough>","<cry>","<gasp>","<giggle>","<groan>","<growl>","<grunt>","<grr>","<hiss>","<laugh>","<laughter>","<moan>","<pant>","<pff>","<phew>","<scream>","<shout>","<shriek>","<sigh>","<sighs>","<sneeze>","<snicker>","<snort>","<sob>","<throat-clearing>","<tsk>","<whimper>","<whispers>","<whispering>","<yawn>","<short pause>","<long pause>"}
def new_id(slot):
    for suf in ("","-alt","-alt2","-alt3","-alt4","-alt5"):
        c=slot+suf
        if c not in used_ids: used_ids.add(c); return c
    raise SystemExit("no free id for "+slot)
rows=[]; flags=collections.Counter()
with open(f"{OUT}/tts_input.jsonl","w",encoding="utf-8") as fj:
    for b in sorted(chosen,key=lambda b:(key[b]["orig_script_id"],rank(b))):
        k=key[b]; x=rec[b]; slot=k["orig_script_id"]; p=x["slot"]["profile"]; text=x["views"]["tts_spoken"]; nid=new_id(slot)
        voice=pick_voice(slot,p["gender"],p["age_band"],vm); spoken=TAG.sub(" ",text); words=len(spoken.split()); es=round(words/2.6,1); fl=[]
        if re.search(r"[A-Za-z0-9]",spoken): fl.append("latin_or_digit")
        if any(t not in OFFICIAL for t in TAG.findall(text)): fl.append("unknown_tag")
        if es<10: fl.append("est_under_10s")
        if es>58: fl.append("est_over_58s")
        for q in fl: flags[q]+=1
        fj.write(json.dumps({"id":nid,"text":text,"voice":voice},ensure_ascii=False)+"\n")
        r=S[b]; rows.append({"id":nid,"slot":slot,"blind_id":b,"writer":key[b]["source_writer"],"score_group":r["group"],"overall":round(ov(r),2),**{c:r[c] for c in K},"max_cos_to_delivered":round(dmax.get(b,0),4),"planned_s":k["planned_s"],"est_s":es,"words":words,"voice":voice,"gender":p["gender"],"age_band":p["age_band"],"register":p["speech_register"],"mode":x["slot"]["mode"],"hard_case":x["slot"]["hard_case_type"],"domain":x["domain"],"flags":"|".join(fl)})
with open(f"{OUT}/selection_manifest.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
open(f"{OUT}/README.txt","w").write("Run 8: Haiku- and Luna-written clips (no Muse), all five dimensions >= 6.5, Granite gate raised to cosine >= 0.96 (with >= 1 shared 4-word run) so the 0.95-0.96 band is admitted; checked vs all 9,634 clips rendered so far and within the selection. Multiple versions per slot allowed. ids: <slot> if free, else <slot>-alt, -alt2, ...; column 'slot' has the original slot.\n")
w=collections.Counter(r["writer"] for r in rows); print("by writer:",dict(w),"| est real h by writer:",{k:round(sum(est(b) for b in chosen if key[b]["source_writer"]==k),2) for k in w})
print("FINAL: %d clips | ids unique %d | any id already used: %d | voices %d | flags %s"%(len(rows),len({r['id'] for r in rows}),len({r['id'] for r in rows}&{json.loads(l)['id'] for p in ('submission_synthetic','submission_synthetic_run3','submission_synthetic_run7') for l in open(f'~/Desktop/{p}/manifest.jsonl',encoding='utf-8') if l.strip()}),len({r['voice'] for r in rows}),dict(flags)))

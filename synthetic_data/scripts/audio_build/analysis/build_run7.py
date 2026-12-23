import os, sys, json, csv, glob, re, collections, statistics as st
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
sys.path.insert(0,"~/Synthetic-Data-Generation-clone/src"); sys.path.insert(0,"~/Synthetic-Data-Generation-clone/scripts/single_model")
from sdg.voices import pick_voice, load_voice_map
from similarity_record import four_grams, MODEL
from sentence_transformers import SentenceTransformer
B="~/Desktop/luna_haiku_scoring/combined"; T="~/Desktop/tts_audio"; OUT=f"{T}/run7"
K=("intent","meaning","entities","entailment","naturalness"); COS=0.95; RATIO=0.947; MUSE_CAP=500
TH={"intent":6,"meaning":7,"entities":6,"entailment":6,"naturalness":6}
os.makedirs(OUT,exist_ok=True)
key={r["blind_id"]:r for r in csv.DictReader(open(f"{B}/PRIVATE_key_do_not_show_haiku.csv",encoding="utf-8"))}
rec={}
for l in open(f"{B}/records.jsonl",encoding="utf-8"):
    x=json.loads(l); rec[x["script_id"]]=x
done={r["blind_id"] for r in csv.DictReader(open(f"{B}/audio_generated_ids.csv",encoding="utf-8"))}
for rn in ("run2_final_v2","run3","run4","run5","run6_exclude"): done|={r["blind_id"] for r in csv.DictReader(open(f"{T}/{rn}/selection_manifest.csv",encoding="utf-8"))}
sub={key[b]["orig_script_id"] for b in done}; assert len(done)==8042==len(sub)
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
W=lambda b: key[b]["source_writer"]
est=lambda b: float(key[b]["est_s_at_2.6wps"])*RATIO/3600
okf=lambda r: all(r[k]>=v for k,v in TH.items())
cand=sorted([b for b,r in S.items() if b not in done and okf(r) and not mb(b)],key=rank)
model=SentenceTransformer(MODEL)
items=[dict(id=b,dom=rec[b]["domain"],grp=rec[b]["slot"].get("variant_group_id"),text=rec[b]["views"]["sim_text"],kind="cand") for b in cand]
for b in sorted(done): items.append(dict(id=b,dom=rec[b]["domain"],grp=rec[b]["slot"].get("variant_group_id"),text=rec[b]["views"]["sim_text"],kind="deliv"))
E_=model.encode([i["text"] for i in items],normalize_embeddings=True,batch_size=64,show_progress_bar=False); gr=[four_grams(i["text"]) for i in items]
bydom=collections.defaultdict(list)
for n,i in enumerate(items): bydom[i["dom"]].append(n)
bd=set(); cc=collections.defaultdict(set)
for d,idx in bydom.items():
    M=E_[idx]@E_[idx].T
    for a in range(len(idx)):
        for b in range(a+1,len(idx)):
            ia,ib=idx[a],idx[b]; A,Bb=items[ia],items[ib]
            if A["kind"]=="deliv" and Bb["kind"]=="deliv": continue
            if A["grp"] and A["grp"]==Bb["grp"]: continue
            if float(M[a,b])<COS or not (gr[ia]&gr[ib]): continue
            if A["kind"]=="cand" and Bb["kind"]=="cand": cc[A["id"]].add(Bb["id"]); cc[Bb["id"]].add(A["id"])
            else: bd.add((A if A["kind"]=="cand" else Bb)["id"])
def greedy(pool):
    ch=[]; cs=set()
    for b in pool:
        if b in bd or (cc[b]&cs): continue
        ch.append(b); cs.add(b)
    return ch
full=greedy(cand)
muse_full=[b for b in full if W(b)=="muse"]
keep_muse=set(sorted(muse_full,key=rank)[:MUSE_CAP])          # best 500 Muse by overall
pool2=[b for b in cand if W(b)!="muse" or b in keep_muse]
final=greedy(pool2)
w0=collections.Counter(W(b) for b in full); w1=collections.Counter(W(b) for b in final)
print("before cap: %d clips %.2f h %s"%(len(full),sum(est(b) for b in full),dict(w0)))
print("after cap : %d clips %.2f h %s | Muse removed %d"%(len(final),sum(est(b) for b in final),dict(w1),w0["muse"]-w1["muse"]))
rm=[b for b in muse_full if b not in keep_muse]
print("removed Muse overall: max %.2f min %.2f | kept Muse overall: min %.2f"%(max(ov(S[b]) for b in rm),min(ov(S[b]) for b in rm),min(ov(S[b]) for b in keep_muse)))
print("what removing exactly the lowest 600 would have left: Muse %d"%(len(muse_full)-600))
vm=load_voice_map(f"{T}/run1/voice_map.json"); TAG=re.compile(r"<[^>]+>")
OFFICIAL={"<argh>","<breath>","<heavy breath>","<exhales>","<cackle>","<cheer>","<chuckle>","<chuckles>","<cough>","<cry>","<gasp>","<giggle>","<groan>","<growl>","<grunt>","<grr>","<hiss>","<laugh>","<laughter>","<moan>","<pant>","<pff>","<phew>","<scream>","<shout>","<shriek>","<sigh>","<sighs>","<sneeze>","<snicker>","<snort>","<sob>","<throat-clearing>","<tsk>","<whimper>","<whispers>","<whispering>","<yawn>","<short pause>","<long pause>"}
rows=[]; flags=collections.Counter(); ids=set()
with open(f"{OUT}/tts_input.jsonl","w",encoding="utf-8") as fj:
    for b in sorted(final,key=lambda b:key[b]["orig_script_id"]):
        k=key[b]; x=rec[b]; slot=k["orig_script_id"]; p=x["slot"]["profile"]; text=x["views"]["tts_spoken"]
        nid=f"{slot}-alt"                      # distinct id: the original slot id belongs to the delivered clip
        assert nid not in ids; ids.add(nid)
        voice=pick_voice(slot,p["gender"],p["age_band"],vm); spoken=TAG.sub(" ",text); words=len(spoken.split()); es=round(words/2.6,1); fl=[]
        if re.search(r"[A-Za-z0-9]",spoken): fl.append("latin_or_digit")
        if any(t not in OFFICIAL for t in TAG.findall(text)): fl.append("unknown_tag")
        if es<10: fl.append("est_under_10s")
        if es>58: fl.append("est_over_58s")
        for q in fl: flags[q]+=1
        fj.write(json.dumps({"id":nid,"text":text,"voice":voice},ensure_ascii=False)+"\n")
        r=S[b]; rows.append({"id":nid,"slot":slot,"blind_id":b,"writer":W(b),"score_group":r["group"],"overall":round(ov(r),2),**{c:r[c] for c in K},"planned_s":k["planned_s"],"est_s":es,"words":words,"voice":voice,"gender":p["gender"],"age_band":p["age_band"],"register":p["speech_register"],"mode":x["slot"]["mode"],"hard_case":x["slot"]["hard_case_type"],"domain":x["domain"],"flags":"|".join(fl)})
with open(f"{OUT}/selection_manifest.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
open(f"{OUT}/README.txt","w").write("Run 7: second versions of already-delivered slots (one-per-slot rule lifted). meaning>=7, others>=6, Muse bad excluded, Granite cosine>=0.95 & >=1 shared 4-word run vs all 8,042 delivered clips and within the selection. Muse capped at the best %d by overall. New ids are '<slot>-alt' because '<slot>' is the delivered clip's id; column 'slot' gives the original slot.\n"%MUSE_CAP)
print("FINAL: %d clips | %.2f real h | writers %s | overall mean %.2f min %.2f | slots touched %d (all already delivered: %s) | voices %d | flags %s"%(len(final),sum(est(b) for b in final),dict(w1),st.mean(ov(S[b]) for b in final),min(ov(S[b]) for b in final),len({key[b]['orig_script_id'] for b in final}),all(key[b]['orig_script_id'] in sub for b in final),len({r['voice'] for r in rows}),dict(flags)))
print("unique ids",len(ids),"| any id equal to a delivered slot id:",len(ids&sub))

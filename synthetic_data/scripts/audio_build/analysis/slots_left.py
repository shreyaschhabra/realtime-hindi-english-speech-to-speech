import os, sys, json, csv, glob, collections, statistics as st
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
sys.path.insert(0,"~/Synthetic-Data-Generation-clone/scripts/single_model")
from similarity_record import four_grams, MODEL
from sentence_transformers import SentenceTransformer
B="~/Desktop/luna_haiku_scoring/combined"; T="~/Desktop/tts_audio"
K=("intent","meaning","entities","entailment","naturalness"); COS=0.95
TH={"intent":6,"meaning":7,"entities":6,"entailment":6,"naturalness":6}
key={r["blind_id"]:r for r in csv.DictReader(open(f"{B}/PRIVATE_key_do_not_show_haiku.csv",encoding="utf-8"))}
rec={}
for l in open(f"{B}/records.jsonl",encoding="utf-8"):
    x=json.loads(l); rec[x["script_id"]]=x
sub={json.loads(l)["id"] for p in ("submission_synthetic","submission_synthetic_run3") for l in open(f"~/Desktop/{p}/manifest.jsonl",encoding="utf-8") if l.strip()}
done={r["blind_id"] for r in csv.DictReader(open(f"{B}/audio_generated_ids.csv",encoding="utf-8"))}
for rn in ("run2_final_v2","run3","run4","run5","run6_exclude"): done|={r["blind_id"] for r in csv.DictReader(open(f"{T}/{rn}/selection_manifest.csv",encoding="utf-8"))}
assert {key[b]["orig_script_id"] for b in done}==sub and len(sub)==8042
def load(d):
    R={}
    for f in glob.glob(f"{B}/{d}/batch_*.jsonl"):
        try:
            for l in open(f,encoding="utf-8"):
                if l.strip():
                    r=json.loads(l)
                    if r["id"] in key and all(isinstance(r.get(k),(int,float)) and 0<=r[k]<=10 for k in K): R[r["id"]]=r
        except Exception: pass
    return R
S={**load("results_haiku"),**load("results_grok")}
mb=lambda b: key[b]["source_writer"]=="muse" and key[b]["old_label"]=="bad"
slot2=collections.defaultdict(list)
for b,k in key.items():
    if k["orig_script_id"] not in sub: slot2[k["orig_script_id"]].append(b)
rem=[b for v in slot2.values() for b in v]
print("slots left",len(slot2),"| clips in them",len(rem),"| scored",sum(b in S for b in rem),"| Muse bad",sum(mb(b) for b in rem))
model=SentenceTransformer(MODEL)
items=[dict(id=b,dom=rec[b]["domain"],grp=rec[b]["slot"].get("variant_group_id"),text=rec[b]["views"]["sim_text"],kind="cand") for b in rem]
for b in sorted(done): items.append(dict(id=b,dom=rec[b]["domain"],grp=rec[b]["slot"].get("variant_group_id"),text=rec[b]["views"]["sim_text"],kind="deliv"))
E_=model.encode([i["text"] for i in items],normalize_embeddings=True,batch_size=64,show_progress_bar=False); gr=[four_grams(i["text"]) for i in items]
bydom=collections.defaultdict(list)
for n,i in enumerate(items): bydom[i["dom"]].append(n)
bd=set()
for d,idx in bydom.items():
    M=E_[idx]@E_[idx].T
    for a in range(len(idx)):
        for b in range(a+1,len(idx)):
            ia,ib=idx[a],idx[b]; A,Bb=items[ia],items[ib]
            if A["kind"]==Bb["kind"]: continue
            if A["grp"] and A["grp"]==Bb["grp"]: continue
            if float(M[a,b])>=COS and (gr[ia]&gr[ib]): bd.add((A if A["kind"]=="cand" else Bb)["id"])
okf=lambda r: all(r[k]>=v for k,v in TH.items())
cat=collections.Counter(); ex=collections.defaultdict(list)
for s,v in slot2.items():
    sc=[b for b in v if b in S]
    if not sc: c="no scored clip (unscored Muse-bad)"
    else:
        passing=[b for b in sc if okf(S[b])]
        clear=[b for b in passing if b not in bd]
        if clear:
            nm=[b for b in clear if not mb(b)]
            c="usable now, non-Muse-bad" if nm else "usable now, only Muse-bad versions"
        elif passing: c="passes floors but all passing versions blocked by Granite"
        else:
            best=max(sc,key=lambda b: st.mean(S[b][k] for k in K)); r=S[best]
            fails=[k for k,t in TH.items() if r[k]<t]
            c="scored, fails floors (best version fails: %s)"%("/".join(sorted(fails)))
    cat[c]+=1; ex[c].append(s)
for c,n in sorted(cat.items(),key=lambda x:-x[1]): print("%5d  %s"%(n,c))
fl=collections.Counter()
for c,n in cat.items():
    if c.startswith("scored, fails"): fl["fails floors"]+=n
print("\nscored slots total:",sum(1 for s,v in slot2.items() if any(b in S for b in v)),"| with every version Muse-bad:",sum(1 for v in slot2.values() if all(mb(b) for b in v)))
us=[s for s,v in slot2.items() if any(b in S and okf(S[b]) and b not in bd for b in v)]
print("slots with a clear, floor-passing version:",len(us))
dm=collections.Counter(s.rsplit('-',2)[0] for s in slot2); print("slots left by domain: min",min(dm.values()),"max",max(dm.values()),"| domains",len(dm))
sc_=collections.Counter(rec[v[0]]["slot"]["scenario_id"] for v in slot2.values()); print("scenario cards with slots left:",len(sc_),"of 1030")

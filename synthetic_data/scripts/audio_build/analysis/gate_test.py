import os, sys, json, csv, glob, collections, statistics as st, random
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
sys.path.insert(0,"~/Synthetic-Data-Generation-clone/scripts/single_model")
from similarity_record import four_grams, MODEL
from sentence_transformers import SentenceTransformer
import numpy as np
B="~/Desktop/luna_haiku_scoring/combined"; T="~/Desktop/tts_audio"
K=("intent","meaning","entities","entailment","naturalness"); RATIO=0.947
key={r["blind_id"]:r for r in csv.DictReader(open(f"{B}/PRIVATE_key_do_not_show_haiku.csv",encoding="utf-8"))}
rec={}
for l in open(f"{B}/records.jsonl",encoding="utf-8"):
    x=json.loads(l); rec[x["script_id"]]=x
sub={json.loads(l)["id"] for l in open("~/Desktop/submission_synthetic/manifest.jsonl",encoding="utf-8") if l.strip()}|{json.loads(l)["id"] for l in open("~/Desktop/submission_synthetic_run3/manifest.jsonl",encoding="utf-8") if l.strip()}
done={r["blind_id"] for r in csv.DictReader(open(f"{B}/audio_generated_ids.csv",encoding="utf-8"))}|{r["blind_id"] for r in csv.DictReader(open(f"{T}/run2_final_v2/selection_manifest.csv",encoding="utf-8"))}|{r["blind_id"] for r in csv.DictReader(open(f"{T}/run3/selection_manifest.csv",encoding="utf-8"))}
assert {key[b]["orig_script_id"] for b in done}==sub and len(sub)==6618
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
est=lambda b: float(key[b]["est_s_at_2.6wps"])*RATIO/3600
ov=lambda r: st.mean(r[k] for k in K)
rank=lambda b:(-ov(S[b]),-S[b]["meaning"],-S[b]["entities"],b)
rem=[b for b in key if b not in done and key[b]["orig_script_id"] not in sub]   # Muse bad included
sc=[b for b in rem if b in S]
TH={"intent":6,"meaning":7,"entities":6.5,"entailment":6,"naturalness":6}
okf=lambda r: all(r[k]>=v for k,v in TH.items())
model=SentenceTransformer(MODEL)
items=[dict(id=b,dom=rec[b]["domain"],grp=rec[b]["slot"].get("variant_group_id"),text=rec[b]["views"]["sim_text"],kind="cand") for b in rem]
for b in sorted(done): items.append(dict(id=b,dom=rec[b]["domain"],grp=rec[b]["slot"].get("variant_group_id"),text=rec[b]["views"]["sim_text"],kind="deliv"))
E_=model.encode([i["text"] for i in items],normalize_embeddings=True,batch_size=64,show_progress_bar=False)
gr=[four_grams(i["text"]) for i in items]
bydom=collections.defaultdict(list)
for n,i in enumerate(items): bydom[i["dom"]].append(n)
bd={}; cc=collections.defaultdict(dict); allcos=[]
for d,idx in bydom.items():
    M=E_[idx]@E_[idx].T
    for a in range(len(idx)):
        for b in range(a+1,len(idx)):
            ia,ib=idx[a],idx[b]; A,Bb=items[ia],items[ib]
            if A["kind"]=="deliv" and Bb["kind"]=="deliv": continue
            if A["grp"] and A["grp"]==Bb["grp"]: continue
            c=float(M[a,b]); sh=len(gr[ia]&gr[ib])
            if c<0.93 or not sh: continue
            if A["kind"]=="cand" and Bb["kind"]=="cand": cc[A["id"]][Bb["id"]]=(c,sh); cc[Bb["id"]][A["id"]]=(c,sh)
            else:
                cnd,oth=(ia,ib) if A["kind"]=="cand" else (ib,ia)
                cur=bd.get(items[cnd]["id"])
                if cur is None or c>cur[0]: bd[items[cnd]["id"]]=(c,sh,oth)
print("candidate clips blocked by a delivered clip (rule: cos>=0.93 & >=1 shared 4-gram):",len(bd),"of",len(rem))
cs=np.array([v[0] for v in bd.values()]); shs=np.array([v[1] for v in bd.values()])
print("  cosine of the strongest delivered neighbour: p10 %.3f  median %.3f  p90 %.3f  | share in 0.93-0.95: %.0f%%  0.95-0.97: %.0f%%  >=0.97: %.0f%%"%(np.percentile(cs,10),np.median(cs),np.percentile(cs,90),100*np.mean(cs<0.95),100*np.mean((cs>=0.95)&(cs<0.97)),100*np.mean(cs>=0.97)))
print("  shared 4-word runs with that neighbour: 1: %.0f%%  2-3: %.0f%%  4+: %.0f%%"%(100*np.mean(shs==1),100*np.mean((shs>=2)&(shs<=3)),100*np.mean(shs>=4)))
same_scen=sum(1 for b,v in bd.items() if rec[b]["scenario_id"]==rec[items[v[2]]["id"]]["scenario_id"]); print("  neighbour is from the SAME scenario card: %.0f%%"%(100*same_scen/len(bd)))
def usable(cos_min,sh_min,floors=okf):
    pas=[b for b in sc if floors(S[b])]; by=collections.defaultdict(list)
    for b in sorted(pas,key=rank): by[key[b]["orig_script_id"]].append(b)
    chosen=set(); out=[]
    for s_ in sorted(by,key=lambda x:rank(by[x][0])):
        for b in by[s_]:
            v=bd.get(b)
            if v and v[0]>=cos_min and v[1]>=sh_min: continue
            if any(c>=cos_min and sh>=sh_min for o,(c,sh) in cc.get(b,{}).items() if o in chosen): continue
            chosen.add(b); out.append(b); break
    return out
print("\nUSABLE under your per-dimension floors, Muse bad included, one clip per slot:")
for name,c,s in (("current rule (cos>=0.93, >=1 shared run)",0.93,1),("cos>=0.95, >=1 shared run",0.95,1),("cos>=0.97, >=1 shared run",0.97,1),("cos>=0.93, >=3 shared runs",0.93,3),("cos>=0.95, >=2 shared runs",0.95,2),("cos>=0.97, >=3 shared runs",0.97,3)):
    o=usable(c,s); w=collections.Counter(key[b]["source_writer"] for b in o)
    print("  %-42s %4d clips = %5.1f h | Muse %d Luna %d Haiku %d"%(name,len(o),sum(est(b) for b in o),w["muse"],w["luna"],w["haiku"]))
# examples
random.seed(3)
def show(lo,hi,n):
    pool=[(b,v) for b,v in bd.items() if lo<=v[0]<hi and b in S and okf(S[b])]
    for b,v in random.sample(pool,min(n,len(pool))):
        print("   cos %.3f shared %d | NEW  : %s\n                          | DELIV: %s"%(v[0],v[1],items[[i["id"] for i in items].index(b)]["text"][:150],items[v[2]]["text"][:150]))
print("\nEXAMPLES, borderline (cos 0.93-0.945), the ones a looser gate would free:"); show(0.93,0.945,4)
print("\nEXAMPLES, clear duplicates (cos >= 0.97):"); show(0.97,1.01,3)

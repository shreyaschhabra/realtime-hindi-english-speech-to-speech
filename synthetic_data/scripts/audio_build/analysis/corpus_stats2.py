import os, sys, json, csv, glob, collections, statistics as st
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
sys.path.insert(0,"~/Synthetic-Data-Generation-clone/scripts/single_model")
from similarity_record import four_grams, MODEL
from sentence_transformers import SentenceTransformer
B="~/Desktop/luna_haiku_scoring/combined"; T="~/Desktop/tts_audio"
K=("intent","meaning","entities","entailment","naturalness"); RATIO=0.947
key={r["blind_id"]:r for r in csv.DictReader(open(f"{B}/PRIVATE_key_do_not_show_haiku.csv",encoding="utf-8"))}
rec={}
for l in open(f"{B}/records.jsonl",encoding="utf-8"):
    x=json.loads(l); rec[x["script_id"]]=x
sub={json.loads(l)["id"] for l in open("~/Desktop/submission_synthetic/manifest.jsonl",encoding="utf-8") if l.strip()}
done={r["blind_id"] for r in csv.DictReader(open(f"{B}/audio_generated_ids.csv",encoding="utf-8"))}|{r["blind_id"] for r in csv.DictReader(open(f"{T}/run2_final_v2/selection_manifest.csv",encoding="utf-8"))}|{r["blind_id"] for r in csv.DictReader(open(f"{T}/run3/selection_manifest.csv",encoding="utf-8"))}
assert {key[b]["orig_script_id"] for b in done}==sub and len(sub)==6618, (len(done),len(sub))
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
H,G=load("results_haiku"),load("results_grok"); S={**H,**G}
mb=lambda b: key[b]["source_writer"]=="muse" and key[b]["old_label"]=="bad"
est=lambda b: float(key[b]["est_s_at_2.6wps"])*RATIO/3600
ov=lambda r: st.mean(r[k] for k in K); mn=lambda r: min(r[k] for k in K)
_=("POOL",len(key),"clips | slots",len({k["orig_script_id"] for k in key.values()}))
print("delivered: %d clips / %d slots | Muse bad (undelivered): %d"%(len(done),len(sub),sum(1 for b in key if mb(b) and b not in done)))
rem=[b for b in key if not mb(b) and b not in done and key[b]["orig_script_id"] not in sub]
sibs=[b for b in key if not mb(b) and b not in done and key[b]["orig_script_id"] in sub]
print("not delivered, not Muse bad: %d clips in undelivered slots (%d slots) + %d clips that are other versions of delivered slots (unusable under one-per-slot)"%(len(rem),len({key[b]['orig_script_id'] for b in rem}),len(sibs)))
sc=[b for b in rem if b in S]; un=[b for b in rem if b not in S]
print("  scored %d (Haiku set %d, Grok set %d) | unscored %d (%.1f h) | slots with no scored clip: %d"%(len(sc),sum(b in H for b in sc),sum(b in G for b in sc),len(un),sum(est(b) for b in un),len({key[b]['orig_script_id'] for b in un}-{key[b]['orig_script_id'] for b in sc})))
print("  scored clips by writer:",dict(collections.Counter(key[b]["source_writer"] for b in sc)))
# Granite vs delivered over all remaining (scored + unscored)
model=SentenceTransformer(MODEL)
items=[dict(id=b,dom=rec[b]["domain"],grp=rec[b]["slot"].get("variant_group_id"),text=rec[b]["views"]["sim_text"],kind="cand") for b in rem]
for b in sorted(done): items.append(dict(id=b,dom=rec[b]["domain"],grp=rec[b]["slot"].get("variant_group_id"),text=rec[b]["views"]["sim_text"],kind="deliv"))
E_=model.encode([i["text"] for i in items],normalize_embeddings=True,batch_size=64,show_progress_bar=False)
gr=[four_grams(i["text"]) for i in items]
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
            if float(M[a,b])<0.93 or not (gr[ia]&gr[ib]): continue
            if A["kind"]=="cand" and Bb["kind"]=="cand": cc[A["id"]].add(Bb["id"]); cc[Bb["id"]].add(A["id"])
            else: bd.add((A if A["kind"]=="cand" else Bb)["id"])
print("\nGranite vs the 6,618 delivered clips: blocked %d of %d remaining clips (%.0f%%) | scored: %d blocked, %d clear | unscored: %d blocked, %d clear"%(len(bd),len(rem),100*len(bd)/len(rem),sum(b in bd for b in sc),sum(b not in bd for b in sc),sum(b in bd for b in un),sum(b not in bd for b in un)))
rank=lambda b:(-ov(S[b]),-S[b]["meaning"],-S[b]["entities"],b)

TH={"intent":6,"meaning":7,"entities":6.5,"entailment":6,"naturalness":6}
ok=lambda r: all(r[k]>=v for k,v in TH.items())
passing=[b for b in sc if ok(S[b])]
print("\n=== per-dimension floors: meaning>=7, entities>=6.5, intent/entailment/naturalness>=6 ===")
print("scored clips in undelivered slots (not Muse bad):",len(sc),"| pass the floors:",len(passing),"(%d slots)"%len({key[b]['orig_script_id'] for b in passing}))
print("  of the passing clips, blocked by Granite vs delivered:",sum(b in bd for b in passing),"| clear:",sum(b not in bd for b in passing))
by=collections.defaultdict(list)
for b in sorted(passing,key=rank): by[key[b]["orig_script_id"]].append(b)
chosen=set(); out=[]
for s_ in sorted(by,key=lambda x:rank(by[x][0])):
    for b in by[s_]:
        if b in bd or (cc[b]&chosen): continue
        chosen.add(b); out.append(b); break
w=collections.Counter(key[b]["source_writer"] for b in out)
print("USABLE (one per slot, Granite vs delivered + within selection): %d clips = %.1f real h | Muse %d Luna %d Haiku %d"%(len(out),sum(est(b) for b in out),w["muse"],w["luna"],w["haiku"]))
print("  groups: Haiku set %d, Grok set %d | overall mean %.2f | lowest per dim:"%(sum(b in H for b in out),sum(b in G for b in out),st.mean(ov(S[b]) for b in out)),{k:min(S[b][k] for b in out) for k in TH})
print("  est length under 10 s:",sum(1 for b in out if float(key[b]["est_s_at_2.6wps"])<10),"| domains covered:",len({rec[b]["domain"] for b in out}))
for k,v in TH.items(): print("   %-11s <%s would have removed %d of %d scored-clear-of-Granite clips"%(k,v,sum(1 for b in sc if b not in bd and S[b][k]<v),sum(1 for b in sc if b not in bd)))
ucl=[b for b in un if b not in bd]; usl={key[b]["orig_script_id"] for b in ucl}-{key[b]["orig_script_id"] for b in out}
print("UNSCORED still to come: %d clips clear of Granite (%.1f h); expect roughly 70-80%% to pass these looser floors"%(len(ucl),sum(est(b) for b in ucl)))

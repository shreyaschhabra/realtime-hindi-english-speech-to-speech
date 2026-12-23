import os, sys, json, csv, glob, collections, statistics as st
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
sys.path.insert(0,"~/Synthetic-Data-Generation-clone/scripts/single_model")
from similarity_record import four_grams, MODEL
from sentence_transformers import SentenceTransformer
B="~/Desktop/luna_haiku_scoring/combined"; T="~/Desktop/tts_audio"
K=("intent","meaning","entities","entailment","naturalness"); COS=0.95; RATIO=0.947
TH={"intent":6,"meaning":7,"entities":6,"entailment":6,"naturalness":6}
key={r["blind_id"]:r for r in csv.DictReader(open(f"{B}/PRIVATE_key_do_not_show_haiku.csv",encoding="utf-8"))}
rec={}
for l in open(f"{B}/records.jsonl",encoding="utf-8"):
    x=json.loads(l); rec[x["script_id"]]=x
done={r["blind_id"] for r in csv.DictReader(open(f"{B}/audio_generated_ids.csv",encoding="utf-8"))}
for rn in ("run2_final_v2","run3","run4","run5","run6_exclude"): done|={r["blind_id"] for r in csv.DictReader(open(f"{T}/{rn}/selection_manifest.csv",encoding="utf-8"))}
sub={key[b]["orig_script_id"] for b in done}; assert len(done)==8042==len(sub)
hand_dropped={r["id"] for r in csv.DictReader(open(f"{T}/run5/dropped_after_manual_read.csv"))}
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
ov=lambda r: st.mean(r[k] for k in K); rank=lambda b:(-ov(S[b]),-S[b]["meaning"],-S[b]["entities"],b)
mb=lambda b: key[b]["source_writer"]=="muse" and key[b]["old_label"]=="bad"
est=lambda b: float(key[b]["est_s_at_2.6wps"])*RATIO/3600
okf=lambda r: all(r[k]>=v for k,v in TH.items())
model=SentenceTransformer(MODEL)
def run(label,allow_mb):
    cand=[b for b,r in S.items() if b not in done and okf(r) and (allow_mb or not mb(b)) and not (mb(b) and key[b]["orig_script_id"] in hand_dropped)]
    cand.sort(key=rank)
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
    chosen=[]; cs=set()
    for b in cand:
        if b in bd or (cc[b]&cs): continue
        chosen.append(b); cs.add(b)
    newslot=[b for b in chosen if key[b]["orig_script_id"] not in sub]
    oldslot=[b for b in chosen if key[b]["orig_script_id"] in sub]
    perslot=collections.Counter(key[b]["orig_script_id"] for b in chosen)
    w=collections.Counter(key[b]["source_writer"] for b in chosen)
    print("\n=== %s ==="%label)
    print("pass floors (not yet rendered): %d | blocked by delivered: %d | blocked by another new pick: %d"%(len(cand),len(bd),len(cand)-len(bd)-len(chosen)))
    print("SELECTED: %d clips = %.2f real h | writers %s | mean overall %.2f"%(len(chosen),sum(est(b) for b in chosen),dict(w),st.mean(ov(S[b]) for b in chosen)))
    print("  in slots not yet delivered: %d (%.2f h) | extra versions of already-delivered slots: %d (%.2f h)"%(len(newslot),sum(est(b) for b in newslot),len(oldslot),sum(est(b) for b in oldslot)))
    print("  clips per slot among selected: %s | scenario cards touched: %d"%(dict(sorted(collections.Counter(perslot.values()).items())),len({rec[b]["slot"]["scenario_id"] for b in chosen})))
    return chosen
a=run("Muse bad excluded, multiple per slot allowed",False)
run("Muse bad included (minus the 63 I dropped by hand), multiple per slot allowed",True)
print("\nfor comparison, one-per-slot gave 336 clips / 2.45 h (run 6).")

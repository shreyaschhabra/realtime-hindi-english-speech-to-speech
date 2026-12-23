import os, sys, json, csv, glob, collections, statistics as st
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
sys.path.insert(0,"~/Synthetic-Data-Generation-clone/scripts/single_model")
from similarity_record import four_grams, MODEL
from sentence_transformers import SentenceTransformer
B="~/Desktop/luna_haiku_scoring/combined"; T="~/Desktop/tts_audio"
K=("intent","meaning","entities","entailment","naturalness"); RATIO=0.947; COS=0.95
key={r["blind_id"]:r for r in csv.DictReader(open(f"{B}/PRIVATE_key_do_not_show_haiku.csv",encoding="utf-8"))}
rec={}
for l in open(f"{B}/records.jsonl",encoding="utf-8"):
    x=json.loads(l); rec[x["script_id"]]=x
sub={json.loads(l)["id"] for p in ("submission_synthetic","submission_synthetic_run3") for l in open(f"~/Desktop/{p}/manifest.jsonl",encoding="utf-8") if l.strip()}
done={r["blind_id"] for r in csv.DictReader(open(f"{B}/audio_generated_ids.csv",encoding="utf-8"))}
for rn in ("run2_final_v2","run3","run4"): done|={r["blind_id"] for r in csv.DictReader(open(f"{T}/{rn}/selection_manifest.csv",encoding="utf-8"))}
assert {key[b]["orig_script_id"] for b in done}==sub and len(sub)==7427,(len(done),len(sub))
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
ov=lambda r: st.mean(r[k] for k in K); mn=lambda r: min(r[k] for k in K)
est=lambda b: float(key[b]["est_s_at_2.6wps"])*RATIO/3600
rank=lambda b:(-ov(S[b]),-S[b]["meaning"],-S[b]["entities"],b)
ismb=lambda b: key[b]["source_writer"]=="muse" and key[b]["old_label"]=="bad"
MB=[b for b in key if ismb(b)]
rem=[b for b in MB if b not in done and key[b]["orig_script_id"] not in sub]
sc=[b for b in rem if b in S]
print("Muse-bad clips: total %d | delivered %d | slot already delivered by another clip %d | in undelivered slots %d | scored %d | unscored %d"%(len(MB),sum(b in done for b in MB),sum(1 for b in MB if b not in done and key[b]["orig_script_id"] in sub),len(rem),len(sc),len(rem)-len(sc)))
for fl in (6,7,7.5,8,8.5):
    print("  all five >= %-3s : %4d clips (%.1f h before gate/one-per-slot)"%(fl,sum(mn(S[b])>=fl for b in sc),sum(est(b) for b in sc if mn(S[b])>=fl)))
c7=[b for b in sc if mn(S[b])>=7]
print("  overall mean among all-five>=7: %.2f | overall >=9: %d | >=8.5: %d | >=8: %d"%(st.mean(ov(S[b]) for b in c7),sum(ov(S[b])>=9 for b in c7),sum(ov(S[b])>=8.5 for b in c7),sum(ov(S[b])>=8 for b in c7)))
# Granite (cos>=0.95 & >=1 shared run) vs ALL delivered (7,427) and within the Muse-bad selection
model=SentenceTransformer(MODEL)
items=[dict(id=b,dom=rec[b]["domain"],grp=rec[b]["slot"].get("variant_group_id"),text=rec[b]["views"]["sim_text"],kind="cand") for b in c7]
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
clear=[b for b in c7 if b not in bd]
print("\nall-five>=7 Muse-bad: blocked by Granite vs delivered (cos>=0.95 & >=1 shared run): %d | clear: %d"%(len(bd),len(clear)))
by=collections.defaultdict(list)
for b in sorted(c7,key=rank): by[key[b]["orig_script_id"]].append(b)
chosen=set(); out=[]
for s_ in sorted(by,key=lambda x:rank(by[x][0])):
    for b in by[s_]:
        if b in bd or (cc[b]&chosen): continue
        chosen.add(b); out.append(b); break
print("USABLE Muse-bad (all five>=7, one per slot, Granite vs delivered + within): %d clips = %.1f real h | overall mean %.2f | minimum overall %.2f | lowest per dim %s"%(len(out),sum(est(b) for b in out),st.mean(ov(S[b]) for b in out),min(ov(S[b]) for b in out),{k:min(S[b][k] for b in out) for k in K}))
top=sorted(out,key=rank)
for n in (100,250,500):
    if len(top)>=n: print("  top %d by overall: %.1f h, overall >= %.2f"%(n,sum(est(b) for b in top[:n]),ov(S[top[n-1]])))
print("  est under 10 s:",sum(1 for b in out if float(key[b]["est_s_at_2.6wps"])<10),"| domains:",len({rec[b]["domain"] for b in out}),"| groups: Haiku set %d, Grok set %d"%(sum(1 for b in out if b in load("results_haiku")),sum(1 for b in out if b not in load("results_haiku"))))
# competition for slots with other writers' clips that also pass 7
oth=0
for b in out:
    s=key[b]["orig_script_id"]
    if any(o!=b and not ismb(o) and o in S and mn(S[o])>=7 for o in key if False): pass
slots_out={key[b]["orig_script_id"] for b in out}
others=collections.Counter()
for o in S:
    if key[o]["orig_script_id"] in slots_out and not ismb(o) and o not in done and mn(S[o])>=7: others[key[o]["orig_script_id"]]+=1
print("  of those slots, %d also have a non-Muse clip scoring >=7 on all five (they would compete under one-per-slot)"%len(others))

import os, sys, json, csv, collections
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
sys.path.insert(0,"~/Synthetic-Data-Generation-clone/scripts/single_model")
from similarity_record import four_grams, MODEL
from sentence_transformers import SentenceTransformer
import numpy as np
B="~/Desktop/luna_haiku_scoring/combined"; T="~/Desktop/tts_audio"
key={r["blind_id"]:r for r in csv.DictReader(open(f"{B}/PRIVATE_key_do_not_show_haiku.csv",encoding="utf-8"))}
rec={}
for l in open(f"{B}/records.jsonl",encoding="utf-8"):
    x=json.loads(l); rec[x["script_id"]]=x
sub={json.loads(l)["id"] for p in ("submission_synthetic","submission_synthetic_run3") for l in open(f"~/Desktop/{p}/manifest.jsonl",encoding="utf-8") if l.strip()}
done={r["blind_id"] for r in csv.DictReader(open(f"{B}/audio_generated_ids.csv",encoding="utf-8"))}|{r["blind_id"] for r in csv.DictReader(open(f"{T}/run2_final_v2/selection_manifest.csv",encoding="utf-8"))}|{r["blind_id"] for r in csv.DictReader(open(f"{T}/run3/selection_manifest.csv",encoding="utf-8"))}
rem=[b for b in key if b not in done and key[b]["orig_script_id"] not in sub]
g=lambda b: rec[b]["slot"].get("variant_group_id")
items=[(b,"cand") for b in rem]+[(b,"deliv") for b in sorted(done)]
model=SentenceTransformer(MODEL)
txt=[rec[b]["views"]["sim_text"] for b,_ in items]
E_=model.encode(txt,normalize_embeddings=True,batch_size=64,show_progress_bar=False); gr=[four_grams(t) for t in txt]
bydom=collections.defaultdict(list)
for n,(b,_) in enumerate(items): bydom[rec[b]["domain"]].append(n)
exempt=[]; blocked_nonexempt=collections.defaultdict(list)   # cand -> list of (cos, neighbour_has_same_group)
for d,idx in bydom.items():
    M=E_[idx]@E_[idx].T
    for a in range(len(idx)):
        for b in range(a+1,len(idx)):
            ia,ib=idx[a],idx[b]; (ba,ka),(bb,kb)=items[ia],items[ib]
            if {ka,kb}!={"cand","deliv"}: continue
            c=float(M[a,b])
            if c<0.93 or not (gr[ia]&gr[ib]): continue
            cand,oth=(ba,bb) if ka=="cand" else (bb,ba)
            same=bool(g(cand)) and g(cand)==g(oth)
            if same: exempt.append((cand,oth,c))
            else: blocked_nonexempt[cand].append((oth,c))
cand_g=[b for b in rem if g(b)]
print("remaining candidates:",len(rem),"| in a minimal pair:",len(cand_g),"| whose partner half is already delivered:",sum(1 for b in cand_g if any(g(d)==g(b) for d in done)))
print("pairs (candidate, DELIVERED partner of the same variant group) that WOULD hit the rule (cos>=0.93 & shared 4-gram) but are exempt:",len(exempt),"| distinct candidates saved by the exemption:",len({c for c,_,_ in exempt}))
if exempt:
    cs=[c for _,_,c in exempt]; print("  cosine of those exempt partner pairs: median %.3f, max %.3f"%(np.median(cs),max(cs)))
bl=set(blocked_nonexempt)
print("candidates blocked by a NON-partner delivered clip:",len(bl),"| of which in a minimal pair:",len(bl&set(cand_g)))
inpair=bl&set(cand_g)
# blocked minimal-pair candidates: is their blocker a different slot of the same scenario, and does it differ in the pair axis?
both=sum(1 for b in inpair if any(g(o) and g(o)!=g(b) for o,_ in blocked_nonexempt[b])); print("  of those, blocker belongs to a DIFFERENT variant group:",both,"| blocker has no group:",sum(1 for b in inpair if all(not g(o) for o,_ in blocked_nonexempt[b])))
ex=list(inpair)[:3]
for b in ex:
    o,c=max(blocked_nonexempt[b],key=lambda t:t[1]); print("  e.g. %s (group %s, half %s, differs in %s) blocked by %s (group %s) cos %.3f"%(key[b]["orig_script_id"],g(b),rec[b]["slot"].get("pair_half"),rec[b]["slot"].get("pair_differs_in"),key[o]["orig_script_id"],g(o),c))
# delivered minimal pairs: are both halves delivered?
dg=collections.defaultdict(set)
for b in done:
    if g(b): dg[g(b)].add(key[b]["orig_script_id"])
allg=collections.defaultdict(set)
for b in key:
    if g(b): allg[g(b)].add(key[b]["orig_script_id"])
full=sum(1 for k,v in dg.items() if v==allg[k]); half=sum(1 for k,v in dg.items() if v!=allg[k])
print("variant groups with at least one delivered slot:",len(dg),"| all slots delivered:",full,"| only some delivered (the rest are minimal-pair partners still available):",half)

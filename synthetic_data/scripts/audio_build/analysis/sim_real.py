import os, sys, json, csv, glob, random, collections, statistics as st, difflib, re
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
done={r["blind_id"] for r in csv.DictReader(open(f"{B}/audio_generated_ids.csv",encoding="utf-8"))}
for rn in ("run2_final_v2","run3","run4","run5","run6_exclude"): done|={r["blind_id"] for r in csv.DictReader(open(f"{T}/{rn}/selection_manifest.csv",encoding="utf-8"))}
rem=[b for b in key if b not in done]          # every undelivered clip
real=lambda b: " ".join(s["hi_text"] for s in rec[b]["ps_record_stub"]["sentences"])
toks=lambda t: re.findall(r"[ऀ-ॿ]+",t)
items=[(b,"c") for b in rem]+[(b,"d") for b in sorted(done)]
model=SentenceTransformer(MODEL)
E_=model.encode([rec[b]["views"]["sim_text"] for b,_ in items],normalize_embeddings=True,batch_size=64,show_progress_bar=False)
gr=[four_grams(rec[b]["views"]["sim_text"]) for b,_ in items]
bydom=collections.defaultdict(list)
for n,(b,_) in enumerate(items): bydom[rec[b]["domain"]].append(n)
best={}   # candidate -> (cos, shared, delivered neighbour)
for d,idx in bydom.items():
    M=E_[idx]@E_[idx].T
    for a in range(len(idx)):
        for c in range(a+1,len(idx)):
            ia,ic=idx[a],idx[c]
            if items[ia][1]==items[ic][1]: continue
            g1,g2=rec[items[ia][0]]["slot"].get("variant_group_id"),rec[items[ic][0]]["slot"].get("variant_group_id")
            if g1 and g1==g2: continue
            cs=float(M[a,c]); sh=len(gr[ia]&gr[ic])
            if cs<0.93 or not sh: continue
            cand,dl=(items[ia][0],items[ic][0]) if items[ia][1]=="c" else (items[ic][0],items[ia][0])
            if cand not in best or cs>best[cand][0]: best[cand]=(cs,sh,dl)
print("candidate clips with a delivered neighbour at cosine>=0.93 & shared run:",len(best))
def metrics(a,b):
    ta,tb=toks(real(a)),toks(real(b)); sa,sb=set(ta),set(tb)
    jac=len(sa&sb)/len(sa|sb); seq=difflib.SequenceMatcher(None,ta,tb).ratio()
    return jac,seq
bands=[("0.93-0.95",0.93,0.95),("0.95-0.96",0.95,0.96),("0.96-0.97",0.96,0.97),(">=0.97",0.97,1.01)]
print("\nraw-text overlap by band (Hindi word Jaccard / ordered-word match ratio, median):")
rows=collections.defaultdict(list)
for b,(cs,sh,dl) in best.items():
    for n,lo,hi in bands:
        if lo<=cs<hi: rows[n].append((b,dl,cs,sh)+metrics(b,dl))
for n,_,_ in bands:
    r=rows[n]; print("  %-10s n=%4d | word overlap %.2f | in-order match %.2f | shared 4-grams median %d | same scenario %d%%"%(n,len(r),st.median(x[4] for x in r),st.median(x[5] for x in r),st.median(x[3] for x in r),100*sum(rec[x[0]]["slot"]["scenario_id"]==rec[x[1]]["slot"]["scenario_id"] for x in r)/len(r)))
random.seed(5)
for n,_,_ in bands[1:]:
    print("\n##### EXAMPLES, cosine band %s #####"%n)
    for b,dl,cs,sh,j,s in random.sample(rows[n],3):
        print("--- cos %.3f | shared 4-grams %d | word overlap %.2f | in-order %.2f | %s vs %s"%(cs,sh,j,s,key[b]["source_writer"],key[dl]["source_writer"]))
        print("  NEW      :",real(b)[:330]); print("  DELIVERED:",real(dl)[:330])

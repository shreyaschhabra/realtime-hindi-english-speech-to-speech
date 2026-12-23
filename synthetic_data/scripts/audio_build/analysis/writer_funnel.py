import os, sys, json, csv, glob, collections, statistics as st
K=("intent","meaning","entities","entailment","naturalness")
TH={"intent":6,"meaning":7,"entities":6,"entailment":6,"naturalness":6}
B="~/Desktop/luna_haiku_scoring/combined"; T="~/Desktop/tts_audio"
key={r["blind_id"]:r for r in csv.DictReader(open(f"{B}/PRIVATE_key_do_not_show_haiku.csv",encoding="utf-8"))}
rec={}
for l in open(f"{B}/records.jsonl",encoding="utf-8"):
    x=json.loads(l); rec[x["script_id"]]=x
done={r["blind_id"] for r in csv.DictReader(open(f"{B}/audio_generated_ids.csv",encoding="utf-8"))}
for rn in ("run2_final_v2","run3","run4","run5","run6_exclude"): done|={r["blind_id"] for r in csv.DictReader(open(f"{T}/{rn}/selection_manifest.csv",encoding="utf-8"))}
sub={key[b]["orig_script_id"] for b in done}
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
W=lambda b: key[b]["source_writer"]
ov=lambda r: st.mean(r[k] for k in K)
ok=lambda r: all(r[k]>=v for k,v in TH.items())
ws=("haiku","luna","muse")
print("%-8s %6s %6s %7s %9s %9s %8s"%("","total","scored","pass","pass %","used","used %"))
for w in ws:
    allb=[b for b in key if W(b)==w]; sc=[b for b in allb if b in S]; ps=[b for b in sc if ok(S[b])]
    print("%-8s %6d %6d %7d %8.0f%% %9d %7.0f%%"%(w,len(allb),len(sc),len(ps),100*len(ps)/len(sc),sum(b in done for b in allb),100*sum(b in done for b in allb)/len(allb)))
print("\nper-writer mean scores (scored clips):")
for w in ws:
    sc=[b for b in key if W(b)==w and b in S]
    print(" %-6s"%w,"overall %.2f |"%st.mean(ov(S[b]) for b in sc)," ".join("%s %.2f"%(k[:4],st.mean(S[b][k] for b in sc)) for k in K))
print("\nclips per slot by writer (does every writer write every slot?):")
slots=collections.defaultdict(set)
for b,k in key.items(): slots[k["orig_script_id"]].add(W(b))
print(" slots with a Haiku version:",sum("haiku" in v for v in slots.values()),"| Luna:",sum("luna" in v for v in slots.values()),"| Muse:",sum("muse" in v for v in slots.values()),"| of",len(slots))
print("\nwho won each delivered slot, and what else competed:")
won=collections.Counter(W(b) for b in done)
print(" winners:",dict(won))
# for delivered slots: if the slot had a haiku version, how often did haiku win
slot2b=collections.defaultdict(list)
for b,k in key.items(): slot2b[k["orig_script_id"]].append(b)
for w in ws:
    have=[s for s in sub if any(W(b)==w for b in slot2b[s])]
    wins=sum(1 for s in have if any(W(b)==w and b in done for b in slot2b[s]))
    print(" slots delivered where %s had a version: %d | %s's version was the one rendered: %d (%.0f%%)"%(w,len(have),w,wins,100*wins/len(have)))
# lost slots: haiku clips passing floors but slot delivered by another writer
for w in ws:
    ps=[b for b in key if W(b)==w and b in S and ok(S[b])]
    lost=[b for b in ps if key[b]["orig_script_id"] in sub and b not in done]
    print(" %s clips passing the floors: %d | rendered %d | slot taken by another version %d | still unused %d"%(w,len(ps),sum(b in done for b in ps),len(lost),sum(1 for b in ps if key[b]['orig_script_id'] not in sub)))
# head-to-head within slots both passing
print("\nhead-to-head: slots where >=2 writers both pass the floors; who has the highest overall:")
hh=collections.Counter(); n=0
for s,v in slot2b.items():
    c=[b for b in v if b in S and ok(S[b])]
    if len({W(b) for b in c})>=2:
        n+=1; hh[W(max(c,key=lambda b:ov(S[b])))]+=1
print(" slots",n,dict(hh))
# by scoring set
print("\nscoring set per writer (scored clips): haiku-set / grok-set")
for w in ws:
    sc=[b for b in key if W(b)==w and b in S]
    print(" %-6s %d / %d"%(w,sum(b in H for b in sc),sum(b in G for b in sc)))

import sys, csv, collections
from pathlib import Path
REPO=Path.home()/"Synthetic-Data-Generation-clone"; SP=Path(sys.argv[1])
sys.path[:0]=[str(REPO/"scripts"/"report"),str(REPO/"scripts"/"single_model"),str(REPO/"scripts"),str(REPO/"src")]
import make_figures as mf
_,plans=mf.plan(); plan={p.slot_id:p for p in plans}
todo=[l.strip() for l in open(SP/"target_slots_all.txt") if l.strip()]
ren={r["scenario_id"]:int(r["clips_rendered"]) for r in csv.DictReader(open(REPO/"docs/report/data/audio_build/coverage_by_scenario.csv"))}
v=lambda x:str(getattr(x,"value",x))
def gaps(s):
    p=plan[s]; n=ren.get(p.scenario_id,0); g=[]
    if n==0: g.append("card_empty")
    elif n<=3: g.append("card_1to3")
    if p.pair_half: g.append("pair_half")
    if v(p.mode) in("announcement","voice_note"): g.append("announce_voice")
    if v(p.hard_case_type)=="condition": g.append("condition")
    return g
G={s:gaps(s) for s in todo}
c=collections.Counter(len(g) for g in G.values()); print("gaps per slot:",dict(sorted(c.items())))
for k in ("card_empty","card_1to3","pair_half","announce_voice","condition"):
    print(k, sum(k in g for g in G.values()))
inter=[s for s in todo if len(G[s])>=2]; one=[s for s in todo if len(G[s])==1]
h=lambda L:round(sum(plan[s].target_s for s in L)/3600,1)
print("in >=2 gaps:",len(inter),h(inter),"h | exactly 1:",len(one),h(one),"h | in >=1:",len(inter)+len(one),h(inter+one),"h")
order=sorted([s for s in todo if G[s]],key=lambda s:(-len(G[s]),"card_empty" not in G[s],s))
open(SP/"target_slots_gaps.txt","w").write("\n".join(order)+"\n")

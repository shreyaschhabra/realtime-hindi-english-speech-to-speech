import json, csv, glob, re, statistics as st, os, html
B="~/Desktop/luna_haiku_scoring/combined"; T="~/Desktop/tts_audio"; H="~/Desktop"
K=("intent","meaning","entities","entailment","naturalness")
key={r["blind_id"]:r for r in csv.DictReader(open(f"{B}/PRIVATE_key_do_not_show_haiku.csv",encoding="utf-8"))}
id2b={}
for f in (f"{T}/run1/selection_manifest_final.csv",*[f"{T}/{r}/selection_manifest.csv" for r in ("run2_final_v2","run3","run4","run5","run6_exclude","run7","run8")]):
    for r in csv.DictReader(open(f,encoding="utf-8")): id2b[r["id"]]=r["blind_id"]
def load(d,tag):
    R={}
    for f in glob.glob(f"{B}/{d}/batch_*.jsonl"):
        try:
            for l in open(f,encoding="utf-8"):
                if l.strip():
                    r=json.loads(l)
                    if r["id"] in key and all(isinstance(r.get(k),(int,float)) for k in K): r["scorer"]=tag; R[r["id"]]=r
        except Exception: pass
    return R
S={**load("results_haiku","Haiku scorer"),**load("results_grok","Grok scorer")}
short={"meta/muse-spark-1.3-contributor":"Muse","claude-haiku-5-5":"Haiku","gpt-6-luna":"Luna"}
run1={r["id"]:r for r in csv.DictReader(open(f"{T}/run1/selection_manifest_final.csv",encoding="utf-8"))}
rows=[]; miss=0
for folder in ("submission_synthetic","submission_synthetic_run3","submission_synthetic_run7"):
    for l in open(f"{H}/{folder}/manifest.jsonl",encoding="utf-8"):
        if not l.strip(): continue
        r=json.loads(l); b=id2b.get(r["id"]); s=S.get(b)
        if not s and r["id"] in run1:
            q=run1[r["id"]]; s={k:float(q[k]) for k in K}; s["scorer"]="run1:"+q["score_group"]
        if not s: miss+=1; continue
        w=short[re.search(r"\((.*?)\)",r["source"]["corpus"]).group(1)]
        sc=[s[k] for k in K]; mn=min(sc)
        rows.append(dict(id=r["id"],f=folder.replace("submission_synthetic","").lstrip("_") or "run1-2",a=f"file://{H}/{folder}/{r['audio']}",d=round(r["duration"],1),v=r["source"]["voice"],w=w,sc=s["scorer"],s=sc,o=round(st.mean(sc),2),m=mn,md=K[sc.index(mn)],t=" ".join(x["hi_text"] for x in r["sentences"]),mb=int(w=="Muse" and key[b]["old_label"]=="bad")))
print("clips with scores:",len(rows),"| without a score match:",miss)
page='''<!doctype html><html lang="hi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Listen: lowest-scored rendered clips</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1c1b19;--mut:#6b6a66;--line:#e2e0da;--acc:#2d5bd3;--bad:#b3261e;--mid:#a86a00;--ok:#237a3b}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--card:#201f1d;--ink:#eceae4;--mut:#9a988f;--line:#34322e;--acc:#7da2ff;--bad:#ff8a80;--mid:#f0b550;--ok:#7fd093}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 16px}
h1{font-size:17px;margin:0 0 8px}.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
select,input,button{font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 10px}
input[type=search]{min-width:200px}button{cursor:pointer}button.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
.sum{color:var(--mut);font-size:13px;margin-top:6px}main{max-width:900px;margin:0 auto;padding:12px 16px 60px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;margin:10px 0}
.top{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;align-items:baseline}.id{font-weight:600;word-break:break-all}
.meta{color:var(--mut);font-size:13px}.scores{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.pill{border:1px solid var(--line);border-radius:999px;padding:2px 9px;font-size:13px;font-variant-numeric:tabular-nums}
.pill b{font-weight:600}.low{color:var(--bad);border-color:var(--bad)}.midc{color:var(--mid);border-color:var(--mid)}.hi{color:var(--ok)}
.ov{margin-left:auto;font-weight:600}audio{width:100%;margin:6px 0}.txt{font-size:15px;white-space:pre-wrap}
.tag{font-size:12px;border:1px solid var(--line);border-radius:6px;padding:0 6px;color:var(--mut)}.mb{color:var(--mid);border-color:var(--mid)}
.empty{color:var(--mut);padding:40px;text-align:center}
</style></head><body>
<header><h1>Rendered clips, lowest scores first</h1>
<div class="bar">
<label>Sort by <select id="sort"><option value="o">Overall (mean of 5)</option><option value="m">Lowest single dimension</option><option value="intent">Intent</option><option value="meaning">Meaning</option><option value="entities">Entities</option><option value="entailment">Entailment</option><option value="naturalness">Naturalness</option></select></label>
<label><select id="dir"><option value="1">lowest first</option><option value="-1">highest first</option></select></label>
<select id="writer"><option value="">All writers</option><option>Haiku</option><option>Luna</option><option>Muse</option></select>
<select id="folder"><option value="">All folders</option><option value="run1-2">Folder 1 (runs 1-2)</option><option value="run3">Folder run3 (runs 3-6)</option><option value="run7">Folder run7</option></select>
<select id="scorer"><option value="">All scorers</option></select>
<select id="dimmax"><option value="">Any score</option><option value="9.5">lowest dim &lt; 9.5</option><option value="9">lowest dim &lt; 9</option><option value="8">lowest dim &lt; 8</option><option value="7.5">lowest dim &lt; 7.5</option><option value="7">lowest dim &lt; 7</option></select>
<input id="q" type="search" placeholder="search id or text">
<button id="stop">Stop audio</button></div>
<div class="sum" id="sum"></div></header>
<main id="list"></main><main><div style="text-align:center"><button class="primary" id="more">Show 25 more</button></div></main>
<script>
const D=__DATA__;const DIMS=["intent","meaning","entities","entailment","naturalness"];
let shown=25,view=[];
const cls=v=>v<7?"low":v<8.5?"midc":"hi";
function val(r,k){return k==="o"?r.o:k==="m"?r.m:r.s[DIMS.indexOf(k)]}
function filter(){const w=writer.value,f=folder.value,sc=scorer.value,mx=parseFloat(dimmax.value),q=document.getElementById("q").value.trim().toLowerCase();
 view=D.filter(r=>(!w||r.w===w)&&(!f||r.f===f)&&(!sc||r.sc===sc)&&(isNaN(mx)||r.m<mx)&&(!q||r.id.toLowerCase().includes(q)||r.t.includes(q)));
 const k=sort.value,d=parseInt(dir.value);view.sort((a,b)=>(val(a,k)-val(b,k))*d||(a.o-b.o)*d||a.id.localeCompare(b.id))}
function esc(s){return s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]))}
function render(){const el=document.getElementById("list");el.innerHTML="";
 if(!view.length){el.innerHTML='<div class="empty">No clips match.</div>';more.style.display="none";return}
 view.slice(0,shown).forEach((r,i)=>{const c=document.createElement("div");c.className="card";
  const pills=DIMS.map((k,j)=>`<span class="pill ${cls(r.s[j])}">${k} <b>${r.s[j].toFixed(1)}</b></span>`).join("");
  c.innerHTML=`<div class="top"><span class="id">#${i+1} ${r.id}</span><span class="meta">${r.w}${r.mb?' <span class="tag mb">old Muse-bad label</span>':''} · ${r.v} · ${r.d}s · ${r.f} · ${r.sc}</span></div>
  <div class="scores">${pills}<span class="pill ov ${cls(r.o)}">overall <b>${r.o.toFixed(2)}</b></span><span class="pill ${cls(r.m)}">lowest: ${r.md} <b>${r.m.toFixed(1)}</b></span></div>
  <audio controls preload="none" src="${r.a}"></audio><div class="txt">${esc(r.t)}</div>`;el.appendChild(c)});
 more.style.display=shown>=view.length?"none":"";
 sum.textContent=`${view.length.toLocaleString()} clips match of ${D.length.toLocaleString()} rendered. Showing ${Math.min(shown,view.length)}. Scores are model-reader scores (0-10). Different scorers (shown on each card) use different scales, so compare within a scorer.`}
function update(){shown=25;filter();render()}
["sort","dir","writer","folder","scorer","dimmax"].forEach(id=>document.getElementById(id).addEventListener("change",update));
document.getElementById("q").addEventListener("input",update);
more.onclick=()=>{shown+=25;render()};
stop.onclick=()=>document.querySelectorAll("audio").forEach(a=>a.pause());
document.addEventListener("play",e=>{document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true);
[...new Set(D.map(r=>r.sc))].sort().forEach(v=>{const o=document.createElement("option");o.value=v;o.textContent=v;scorer.appendChild(o)});
update();
</script></body></html>'''
page=page.replace("__DATA__",json.dumps(rows,ensure_ascii=False))
open("~/Desktop/listen_lowest/index.html","w",encoding="utf-8").write(page)
low=sorted(rows,key=lambda r:r["o"])[:5]
print("written index.html, %.1f MB"%(os.path.getsize("~/Desktop/listen_lowest/index.html")/1e6))
print("lowest overall:",[(r["id"],r["o"],r["m"],r["w"]) for r in low])
import collections
print("overall distribution (rendered): min %.2f, p5 %.2f, median %.2f"%(min(r['o'] for r in rows),sorted(r['o'] for r in rows)[len(rows)//20],st.median(r['o'] for r in rows)))
print("lowest single dimension among rendered:",collections.Counter(round(r['m']) for r in rows).most_common(8))
print("audio files exist (sample of 300):",all(os.path.exists(r["a"][7:]) for r in rows[::32]))

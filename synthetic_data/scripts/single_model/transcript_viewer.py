"""Local transcript + audio review interface for a synthetic run (or any folder of transcripts and WAVs).

Usage:  python transcript_viewer.py RUN_DIR [--audio DIR] [--port 8765]
RUN_DIR holds handoff.jsonl and audio/<script_id>.wav (the layout `sdg run` writes). If your data is laid out differently:
  - transcripts: any *.jsonl in RUN_DIR (first one named handoff.jsonl wins). A row needs an id (script_id / id / clip_id / name)
    and text (views.verbatim_l1 / verbatim_l1 / text / transcript / sentence).
  - audio: --audio DIR with <id>.wav (also .mp3 .flac .ogg .m4a); sub-folders are searched.
Serves on 127.0.0.1 only. No network, no keys. Reviewer verdicts and notes are saved to RUN_DIR/review_marks.json.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
ID_KEYS = ("script_id", "id", "clip_id", "name", "utt_id")
TEXT_KEYS = ("verbatim_l1", "text", "transcript", "sentence", "hi_text")


def pick(d: dict, keys):
    for k in keys:
        if k in d and isinstance(d[k], str) and d[k].strip():
            return d[k]
    return None


def find_audio(audio_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in sorted(audio_dir.rglob("*")):
        if p.suffix.lower() in AUDIO_EXT:
            out.setdefault(p.stem, p)
    return out


def dur(p: Path | None):
    if not p or p.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(p)) as w:
            return round(w.getnframes() / w.getframerate(), 2)
    except Exception:
        return None


def load_rows(run: Path, audio_dir: Path) -> list[dict]:
    files = sorted(run.glob("*.jsonl"), key=lambda p: (p.name != "handoff.jsonl", p.name))
    files = [f for f in files if f.name not in ("llm_cache.jsonl", "slots.jsonl")] or files
    if not files:
        sys.exit(f"no .jsonl transcript file in {run}")
    audio = find_audio(audio_dir)
    ctx_path = run / "viewer_context.json"
    ctx = json.loads(ctx_path.read_text(encoding="utf-8")) if ctx_path.exists() else {}
    rows = []
    for line in files[0].read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        views = r.get("views") if isinstance(r.get("views"), dict) else {}
        rid = pick(r, ID_KEYS) or f"row{len(rows)+1}"
        text = pick(views, TEXT_KEYS) or pick(r, TEXT_KEYS) or ""
        slot = r.get("slot") if isinstance(r.get("slot"), dict) else {}
        prof = slot.get("profile") or r.get("profile") or {}
        tts = r.get("tts") if isinstance(r.get("tts"), dict) else {}
        words = len(text.split())
        ap = audio.get(rid)
        d = dur(ap)
        checks = []
        try:
            checks = [c for c in r["checks"]["checks"] if c.get("status") != "pass"]
        except Exception:
            pass
        rows.append({
            "id": rid, "text": text, "audio": ap.relative_to(audio_dir).as_posix() if ap else None, "dur_s": d,
            "target_s": slot.get("target_s"), "words": words, "expected_words": tts.get("expected_words"),
            "wps": round(words / d, 2) if d else None,
            "domain": r.get("domain") or slot.get("domain"), "band": slot.get("duration_band"),
            "mode": slot.get("mode"), "hard_case": slot.get("hard_case_type"), "gender": prof.get("gender"),
            "age": prof.get("age_band"), "register": prof.get("speech_register"),
            "status": r.get("status"), "scenario": r.get("scenario_id"),
            "tts_input": views.get("tts_input"), "tts_spoken": views.get("tts_spoken"),
            "clean_for_mt": views.get("clean_for_mt"), "entities": views.get("entity_spans"),
            "failed_checks": checks, "ctx": ctx.get(rid),
        })
    return rows


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Transcript review</title>
<script>document.documentElement.dataset.theme=localStorage.getItem("theme")||(matchMedia("(prefers-color-scheme:dark)").matches?"dark":"light")</script>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1b;--mut:#6b6b66;--line:#dcdcd6;--acc:#1f5fbf;--ok:#1a7f45;--bad:#b3261e;--maybe:#a66300}
:root[data-theme=dark]{--bg:#121212;--card:#1c1c1b;--ink:#ececea;--mut:#9a9a94;--line:#333330;--acc:#6aa0ff;--ok:#4cc27f;--bad:#ff7a70;--maybe:#e0a040;color-scheme:dark}
#theme{font:inherit;padding:4px 10px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);cursor:pointer}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--ink);height:100vh;display:flex;flex-direction:column}
header{padding:8px 14px;border-bottom:1px solid var(--line);display:flex;gap:12px;align-items:center;flex-wrap:wrap;background:var(--card)}
header b{font-size:15px}header input,header select{font:inherit;padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
#stats{color:var(--mut)}#theme{margin-left:auto}
main{flex:1;display:flex;min-height:0}
#list{width:380px;overflow:auto;border-right:1px solid var(--line);background:var(--card)}
.row{padding:7px 12px;border-bottom:1px solid var(--line);cursor:pointer;display:flex;gap:8px;align-items:flex-start}
.row:hover{background:var(--bg)}.row.sel{background:color-mix(in srgb,var(--acc) 14%,transparent)}
.dot{width:9px;height:9px;border-radius:50%;margin-top:5px;flex:none;background:var(--line)}
.dot.ok{background:var(--ok)}.dot.bad{background:var(--bad)}.dot.maybe{background:var(--maybe)}
.rid{font-size:12px;color:var(--mut)}.snip{font-size:13px;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
#detail{flex:1;overflow:auto;padding:18px 24px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:14px;max-width:920px}
#text{font-size:22px;line-height:1.7;font-family:"Noto Sans Devanagari","Nirmala UI",system-ui,sans-serif}
audio{width:100%;margin:6px 0}
.tags span{display:inline-block;background:var(--bg);border:1px solid var(--line);border-radius:12px;padding:1px 9px;margin:2px 4px 2px 0;font-size:12px;color:var(--mut)}
.tags span.warn{color:var(--bad);border-color:var(--bad)}
.btns button{font:inherit;padding:6px 14px;border:1px solid var(--line);border-radius:7px;background:var(--card);color:var(--ink);cursor:pointer;margin-right:6px}
.btns button.on{color:#fff;border-color:transparent}.btns .ok.on{background:var(--ok)}.btns .bad.on{background:var(--bad)}.btns .maybe.on{background:var(--maybe)}
textarea{width:100%;height:64px;font:inherit;padding:8px;border:1px solid var(--line);border-radius:7px;background:var(--bg);color:var(--ink);margin-top:8px}
h4{margin:0 0 6px;font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--mut)}
pre{white-space:pre-wrap;margin:0;font:inherit;font-family:"Noto Sans Devanagari","Nirmala UI",system-ui,sans-serif;font-size:15px}
kbd{border:1px solid var(--line);border-radius:4px;padding:0 5px;font-size:11px}
.hint{color:var(--mut);font-size:12px}
</style></head><body>
<header><b>Transcript review</b><input id="q" placeholder="search text / id" size="22">
<select id="fdom"><option value="">all domains</option></select><select id="fband"><option value="">all bands</option></select>
<select id="fgen"><option value="">all genders</option></select><select id="fmark"><option value="">all marks</option><option value="none">unmarked</option><option value="ok">ok</option><option value="maybe">unsure</option><option value="bad">bad</option></select>
<select id="fflag"><option value="">any</option><option value="long">audio &gt; 60 s</option><option value="fail">failed a check</option><option value="off">words/s off</option></select>
<button id="theme" title="toggle dark mode"></button><span id="stats"></span></header>
<main><div id="list"></div><div id="detail"><p class="hint">Pick a clip on the left.</p></div></main>
<script>
let ROWS=[],MARKS={},VIEW=[],CUR=-1;
const $=s=>document.querySelector(s);
const esc=s=>(s??"").toString().replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
async function init(){
  ROWS=await (await fetch("/api/rows")).json(); MARKS=await (await fetch("/api/marks")).json();
  for(const [id,key] of [["fdom","domain"],["fband","band"],["fgen","gender"]]){
    const vals=[...new Set(ROWS.map(r=>r[key]).filter(Boolean))].sort();
    $("#"+id).innerHTML+=vals.map(v=>`<option>${esc(v)}</option>`).join("");
  }
  for(const id of ["q","fdom","fband","fgen","fmark","fflag"]) $("#"+id).addEventListener("input",apply);
  apply();
}
function paintTheme(){$("#theme").textContent=document.documentElement.dataset.theme==="dark"?"Light mode":"Dark mode"}
$("#theme").onclick=()=>{const t=document.documentElement.dataset.theme==="dark"?"light":"dark";document.documentElement.dataset.theme=t;localStorage.setItem("theme",t);paintTheme()};
paintTheme();
function apply(){
  const q=$("#q").value.trim().toLowerCase(),d=$("#fdom").value,b=$("#fband").value,g=$("#fgen").value,m=$("#fmark").value,f=$("#fflag").value;
  VIEW=ROWS.filter(r=>(!q||r.id.toLowerCase().includes(q)||r.text.toLowerCase().includes(q))&&(!d||r.domain===d)&&(!b||r.band===b)&&(!g||r.gender===g)
    &&(!m||(m==="none"?!(MARKS[r.id]&&MARKS[r.id].v):(MARKS[r.id]&&MARKS[r.id].v===m)))
    &&(!f||(f==="long"?r.dur_s>60:f==="fail"?r.failed_checks.length:(r.wps&&(r.wps<1.6||r.wps>3.4)))));
  $("#list").innerHTML=VIEW.map((r,i)=>`<div class="row" data-i="${i}"><span class="dot ${(MARKS[r.id]||{}).v||""}"></span><div><div class="rid">${esc(r.id)} · ${r.dur_s??"?"} s</div><div class="snip">${esc(r.text)}</div></div></div>`).join("");
  $("#list").onclick=e=>{const el=e.target.closest(".row");if(el)show(+el.dataset.i)};
  const done=ROWS.filter(r=>MARKS[r.id]&&MARKS[r.id].v).length;
  $("#stats").textContent=`${VIEW.length} shown / ${ROWS.length} clips · reviewed ${done} (ok ${cnt("ok")}, unsure ${cnt("maybe")}, bad ${cnt("bad")})`;
  if(CUR>=0&&VIEW[CUR]) markSel();
}
const cnt=v=>ROWS.filter(r=>(MARKS[r.id]||{}).v===v).length;
function markSel(){document.querySelectorAll(".row").forEach(e=>e.classList.toggle("sel",+e.dataset.i===CUR));}
function tag(t,c){return t?`<span class="${c||""}">${esc(t)}</span>`:""}
function show(i){
  if(i<0||i>=VIEW.length)return; CUR=i; markSel(); const r=VIEW[i],mk=MARKS[r.id]||{};
  document.querySelector(".row.sel")?.scrollIntoView({block:"nearest"});
  const wpsWarn=r.wps&&(r.wps<1.6||r.wps>3.4), longW=r.dur_s>60;
  $("#detail").innerHTML=`
  <div class="card"><h4>${esc(r.id)}</h4>
   ${r.audio?`<audio id="aud" controls preload="metadata" src="/audio/${encodeURI(r.audio)}"></audio>`:`<p class="hint">No audio file found for this id.</p>`}
   <div class="hint">Speed: <button onclick="sp(0.8)">0.8x</button> <button onclick="sp(1)">1x</button> <button onclick="sp(1.25)">1.25x</button> · <kbd>Space</kbd> play/pause <kbd>R</kbd> replay <kbd>J</kbd>/<kbd>K</kbd> next/prev <kbd>1</kbd> ok <kbd>2</kbd> unsure <kbd>3</kbd> bad</div></div>
  <div class="card"><h4>Transcript (verbatim, Devanagari)</h4><div id="text">${esc(r.text)}</div></div>
  <div class="card"><div class="tags">${tag(r.domain)}${tag(r.band)}${tag(r.mode)}${tag(r.hard_case&&r.hard_case!=="none"?"hard: "+r.hard_case:"")}${tag(r.gender)}${tag(r.age)}${tag(r.register)}
   ${tag("audio "+(r.dur_s??"?")+" s"+(r.target_s?" (target "+r.target_s+")":""),longW?"warn":"")}${tag(r.words+" words"+(r.expected_words?" (planned "+r.expected_words+")":""))}${tag(r.wps?r.wps+" words/s":"",wpsWarn?"warn":"")}
   ${(r.failed_checks||[]).map(c=>tag("check: "+(c.check||c.name||JSON.stringify(c)),"warn")).join("")}</div></div>
  <div class="card btns"><h4>Your verdict</h4>
   <button class="ok ${mk.v==="ok"?"on":""}" onclick="setv('ok')">1 · reads and sounds right</button>
   <button class="maybe ${mk.v==="maybe"?"on":""}" onclick="setv('maybe')">2 · unsure</button>
   <button class="bad ${mk.v==="bad"?"on":""}" onclick="setv('bad')">3 · bad</button>
   <textarea id="note" placeholder="notes (what is wrong: words not spoken, extra words, wrong gender, number format…)">${esc(mk.n||"")}</textarea></div>
  ${r.tts_input&&r.tts_input!==r.text?`<div class="card"><h4>Text sent to the speech engine</h4><pre>${esc(r.tts_input)}</pre></div>`:""}
  ${r.clean_for_mt&&r.clean_for_mt!==r.text?`<div class="card"><h4>Clean version for translation</h4><pre>${esc(r.clean_for_mt)}</pre></div>`:""}
  ${r.ctx?ctxPanels(r.ctx,r):`<div class="card"><p class="hint">No prompt / scenario context for this run. Build it with build_viewer_context.py (needs the sdg clone).</p></div>`}
  ${r.entities?`<div class="card"><h4>Entity spans</h4><pre>${esc(typeof r.entities==="string"?r.entities:JSON.stringify(r.entities,null,1))}</pre></div>`:""}`;
  $("#note").addEventListener("change",e=>save(r.id,{n:e.target.value}));
  const a=$("#aud"); if(a) a.playbackRate=window._sp||1;
}
function li(a,f){return (a||[]).map(x=>`<li>${f(x)}</li>`).join("")}
function ctxPanels(c,r){
  const sc=c.scenario||{},b=c.brief||{},hc=c.hard_case||{};
  return `
  <div class="card"><h4>Domain and scenario</h4>
   <div class="tags">${tag(sc.domain||r.domain)}${tag(sc.scenario_id)}${tag(sc.source&&sc.source.model?"written by "+sc.source.model:"")}</div>
   <p><b>${esc(sc.title)}</b> <span class="hint">${esc(sc.setting)}</span></p>
   <p>${esc(sc.scenario)}</p>
   <details><summary class="hint">People in the story (${(sc.people||[]).length}), entities on the card (${(sc.entities||[]).length}), tensions (${(sc.tensions||[]).length})</summary>
    <h4>People</h4><ul>${li(sc.people,p=>`<b>${esc(p.role)}</b>: ${esc(p.description)}`)}</ul>
    <h4>Card entities (words only)</h4><ul>${li(sc.entities,e=>`<b>${esc(e.type)}</b>: ${esc(e.description)}`)}</ul>
    <h4>Tensions</h4><ul>${li(sc.tensions,t=>esc(t))}</ul></details></div>
  <div class="card"><h4>This clip's brief</h4>
   <p><b>${esc(b.speaker_role)}</b> speaking to <b>${esc(b.listener_role)}</b> (${esc(r.gender)} speaker)</p>
   <p><b>Moment:</b> ${esc(b.moment)}<br><b>Goal:</b> ${esc(b.goal)}</p>
   ${hc&&hc.type&&hc.type!=="none"?`<p><b>Hard case:</b> <pre>${esc(JSON.stringify(hc,null,1))}</pre></p>`:""}</div>
  <div class="card"><h4>Entities this clip must contain (value the writer was given)</h4>
   <table style="border-collapse:collapse;width:100%">
   <tr class="hint"><td>slot</td><td>type</td><td>spoken surface</td><td>canonical value</td><td>notes</td></tr>
   ${li0(c.entity_values,e=>`<tr style="border-top:1px solid var(--line)"><td>${esc(e.slot)}</td><td>${esc(e.type)}</td><td><b>${esc(e.surface)}</b></td><td>${esc(e.value)}</td><td>${esc(Object.keys(e.attributes||{}).length?JSON.stringify(e.attributes):"")}</td></tr>`)}</table></div>
  <div class="card"><details><summary><b>Transcript-writer prompt</b> <span class="hint">(${c.prompt.length} characters; ${esc(c.prompt_note)})</span></summary>
   <p class="hint">Template ${esc((c.template_sha256_now||"").slice(0,12))}${c.template_sha256_in_run?" · run recorded "+esc(JSON.stringify(c.template_sha256_in_run)).slice(0,40):""}</p>
   <pre style="font-size:13px;margin-top:8px">${esc(c.prompt)}</pre></details></div>`;
}
function li0(a,f){return (a||[]).map(f).join("")}
function sp(x){window._sp=x;const a=$("#aud");if(a)a.playbackRate=x}
async function save(id,patch){
  MARKS[id]={...(MARKS[id]||{}),...patch};
  await fetch("/api/marks",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id,mark:MARKS[id]})});
  apply(); if(CUR>=0)markSel();
}
async function setv(v){if(CUR<0)return;const r=VIEW[CUR];await save(r.id,{v:(MARKS[r.id]||{}).v===v?"":v});show(Math.min(CUR,VIEW.length-1));}
document.addEventListener("keydown",e=>{
  if(["TEXTAREA","INPUT","SELECT"].includes(e.target.tagName))return;
  const a=$("#aud");
  if(e.key==="j"||e.key==="ArrowDown"){e.preventDefault();show(CUR+1)}
  else if(e.key==="k"||e.key==="ArrowUp"){e.preventDefault();show(CUR-1)}
  else if(e.key===" "&&a){e.preventDefault();a.paused?a.play():a.pause()}
  else if((e.key==="r"||e.key==="R")&&a){a.currentTime=0;a.play()}
  else if(e.key==="1")setv("ok"); else if(e.key==="2")setv("maybe"); else if(e.key==="3")setv("bad");
});
init();
</script></body></html>"""


def make_handler(rows, audio_dir: Path, marks_path: Path):
    marks = json.loads(marks_path.read_text(encoding="utf-8")) if marks_path.exists() else {}
    page = PAGE.encode("utf-8")
    rows_json = json.dumps(rows, ensure_ascii=False).encode("utf-8")
    audio_root = audio_dir.resolve()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code, body: bytes, ctype: str, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if path == "/api/rows":
                return self._send(200, rows_json, "application/json; charset=utf-8")
            if path == "/api/marks":
                return self._send(200, json.dumps(marks, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            if path.startswith("/audio/"):
                p = (audio_root / path[len("/audio/"):]).resolve()
                if audio_root not in p.parents or not p.is_file():
                    return self._send(404, b"not found", "text/plain")
                data = p.read_bytes()
                ctype = mimetypes.guess_type(str(p))[0] or "audio/wav"
                m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
                if m:  # range support so the seek bar works
                    start = int(m.group(1) or 0)
                    end = int(m.group(2)) if m.group(2) else len(data) - 1
                    end = min(end, len(data) - 1)
                    return self._send(206, data[start:end + 1], ctype, {
                        "Content-Range": f"bytes {start}-{end}/{len(data)}", "Accept-Ranges": "bytes"})
                return self._send(200, data, ctype, {"Accept-Ranges": "bytes"})
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/marks":
                return self._send(404, b"not found", "text/plain")
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            marks[body["id"]] = body["mark"]
            marks_path.write_text(json.dumps(marks, ensure_ascii=False, indent=1), encoding="utf-8")
            self._send(200, b"{}", "application/json")

    return H


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--audio", help="folder with <id>.wav (default RUN_DIR/audio, else RUN_DIR)")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    run = Path(a.run_dir)
    audio_dir = Path(a.audio) if a.audio else (run / "audio" if (run / "audio").is_dir() else run)
    rows = load_rows(run, audio_dir)
    n_audio = sum(1 for r in rows if r["audio"])
    print(f"{len(rows)} transcripts, {n_audio} with audio ({audio_dir}); verdicts saved to {run / 'review_marks.json'}")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(rows, audio_dir, run / "review_marks.json"))
    print(f"open http://127.0.0.1:{a.port}/   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())

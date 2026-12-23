"""Build/serve a local v17 review with exact shared and per-attempt prompt text."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(os.environ.get("SDG_REVIEW_RUN_DIR", str(ROOT / "runs/v17_luna_20261106")))


def plain_render(clip):
    """Display annotations as spoken text; no schema validation or quality checks."""
    text = re.sub(r"\{[^{}|]+\|([^{}]*)\}", r"\1", clip)
    text = re.sub(r"\[[a-z_]+:\s*([^\]]*)\]", r"\1", text)
    text = re.sub(r"<[a-z -]+>", "", text)

    def hard(match):
        kind, body = match.group(1), match.group(2)
        parts = [p.strip() for p in body.split("|")]
        words = parts if kind == "repair" else parts[1:]
        return " ".join(part for part in words if part and part != "-")

    text = re.sub(r"\((repair|not|is|if|unless):\s*([^()]*)\)", hard, text)
    return "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())


def build():
    selected = json.loads((RUN / "selection.json").read_text(encoding="utf-8"))
    review_path = RUN / "manual_evaluation.json"
    evaluation = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {"reviews": {}}
    template = (RUN / "config/prompts/writer_single_v17.md").read_text(encoding="utf-8")
    shared = template.split("@@CACHE@@", 1)[0].rstrip()
    requests = {}
    for path in (RUN / "exchange/requests").glob("*.json"):
        r = json.loads(path.read_text(encoding="utf-8"))
        slot, n = r["seed"].removeprefix("planner-v1:").rsplit(":attempt-", 1)
        requests.setdefault(slot, []).append((int(n), r))
    clips = []
    for item in selected["slots"]:
        slot = item["slot"]["slot_id"]
        versions = []
        request_rows = sorted(requests.get(slot, []))
        if not request_rows:
            preview = (RUN / "preflight/prompts" / f"{slot}.md").read_text(encoding="utf-8")
            request_rows = [(1, {"prompt_path": "", "preview": preview, "response_path": "", "key": "pending-" + slot})]
        for number, req in request_rows:
            prompt = Path(req["prompt_path"]).read_text(encoding="utf-8") if req["prompt_path"] else req["preview"]
            prefix, tail = prompt.split("@@CACHE@@", 1)
            assert prefix.rstrip() == shared, f"shared prefix differs: {slot} attempt {number}"
            specific, marker, retry = tail.partition("Your previous attempt was rejected.")
            response_path = Path(req["response_path"]) if req["response_path"] else None
            response = response_path.read_text(encoding="utf-8") if response_path and response_path.is_file() else ""
            if not response.rstrip().endswith("<!-- response_complete -->"):
                response = ""
            response = response.replace("<!-- response_complete -->", "").strip()
            match = re.search(r"(?ms)^## Clip\s*\n(.*)\Z", response)
            clip = match.group(1).strip() if match else ""
            versions.append({"attempt": number, "key": req["key"], "prompt": specific.strip(),
                             "retry_context": (marker + retry).strip() if marker else "", "clip": clip,
                             "plain": plain_render(clip), "response": response, "state": "generated" if clip else "waiting",
                             "response_hash": hashlib.sha256(response.encode("utf-8")).hexdigest() if response else None})
        review = evaluation["reviews"].get(slot)
        if review and not any(v["clip"] and v["attempt"] == review["attempt"] for v in versions):
            review = None
        clips.append({"id": slot, "domain": item["slot"]["domain"], "mix": item["code_mix"],
                      "word_range": item["word_window"], "status": review["action"] if review else "pending", "review": review,
                      "versions": versions})
    data = {"title": "V17 · Luna transcript review", "shared": shared, "clips": clips,
            "completed": all(any(v["clip"] for v in c["versions"]) for c in clips), "updated_at": datetime.now(timezone.utc).isoformat(),
            "evaluation_method": evaluation.get("method", "Direct reading by the coordinating assistant; no automated evaluation."),
            "summary": {"planned": len(clips), "reviewed": sum(bool(c["review"]) for c in clips),
                        "generated": sum(any(v["clip"] for v in c["versions"]) for c in clips)}}
    encoded = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = Path(__file__).with_name("v17_review_template.html").read_text(encoding="utf-8").replace("/*REVIEW_DATA*/", encoded)
    (RUN / "review.html").write_text(page, encoding="utf-8")
    (RUN / "review_state.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8788)
    args = parser.parse_args()
    data = build()
    print(json.dumps(data["summary"]), flush=True)
    if not args.serve:
        return

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *values, **kwargs):
            super().__init__(*values, directory=str(RUN), **kwargs)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path in {"/", "/review.html", "/review_state.json"}:
                build()
                if path == "/":
                    self.path = "/review.html"
            super().do_GET()

        def log_message(self, *_):
            pass

    print(f"Local: http://127.0.0.1:{args.port}/review.html", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

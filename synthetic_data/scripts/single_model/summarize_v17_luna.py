"""Present the coordinating assistant's reading of the 15 Luna drafts; no gates."""
from collections import Counter
import json
from v17_review import RUN, build

def main():
    old_path = RUN / "summary.json"
    if old_path.exists():
        old = json.loads(old_path.read_text(encoding="utf-8"))
        historical = RUN / "gate_summary_before_stop.json"
        if "accepted" in old and not historical.exists():
            historical.write_text(json.dumps(old, indent=2) + "\n", encoding="utf-8")
    data = build()
    dispatches = json.loads((RUN / "exchange/dispatches.json").read_text(encoding="utf-8"))
    completed_replies = sum(p.read_text(encoding="utf-8").rstrip().endswith("<!-- response_complete -->")
                            for p in (RUN / "exchange/responses").glob("*.md"))
    summary = {**data["summary"], "completed": data["completed"], "writer_invocations": len(dispatches),
               "completed_writer_replies": completed_replies, "evaluation": "coordinating assistant direct reading only",
               "actions": dict(Counter(c["status"] for c in data["clips"])),
               "pipeline_status": "stopped by user instruction; no more automated gates or retries",
               "prior_automated_artifacts": "pipeline/ and gate_summary_before_stop.json (historical only)"}
    report = ["# V17 Luna transcripts and my review", "", data["evaluation_method"], "",
              "The automated run was stopped on request. These are the latest existing drafts, plus the missing final draft generated once without gates.", "",
              "```json", json.dumps(summary, indent=2), "```", ""]
    for i, c in enumerate(data["clips"], 1):
        v = next((v for v in reversed(c["versions"]) if v["clip"]), c["versions"][-1])
        r = c["review"]
        report.extend([f"## {i}. {c['id']}", "", f"Language mix: {c['mix']}. Source: attempt {v['attempt']}.", "",
                       v["plain"] or "Pending.", ""])
        if r:
            report.extend([f"**My review: {r['action']}.** Naturalness {r['naturalness']}/5; continuity and logic {r['continuity']}/5.", "", r["notes"], ""])
    (RUN / "transcripts.md").write_text("\n".join(report), encoding="utf-8")
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))

if __name__ == "__main__":
    main()


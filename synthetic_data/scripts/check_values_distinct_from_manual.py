"""Check that the synthetic catalog's values are different from the manual-transcripts set, so the two sets do not overlap. Read-only. Written 31 Oct 2026.

Usage: python scripts/check_values_distinct_from_manual.py [manual_dir] [resources_dir]
  manual_dir: the manual-transcripts project folder (default ~/Desktop/manual transcripts); it needs data/lexicons/ and, optionally, transcripts/transcripts.jsonl

It compares every Devanagari value in names.yaml, places.yaml, lexicon.yaml and loanwords.yaml with (a) the manual lexicons and (b) the entity surfaces that were actually
used in the manual transcripts. Full names are compared whole and by first name and surname. Exit code 1 if any value is shared.
"""
import json
import re
import sys
from pathlib import Path

import yaml

manual = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Desktop/manual transcripts"
res = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "data/resources"
lexd = manual / "data/lexicons"


def tokens(f):
    out = set()
    for line in (lexd / f).read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        out |= {t for t in re.split(r"[ ,]+", line.split(":", 1)[1] if ":" in line else line) if t}
    return out


def phrases(f):
    out = set()
    for line in (lexd / f).read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        out |= {p.strip() for p in (line.split(":", 1)[1] if ":" in line else line).split(",") if p.strip()}
    return out


man_first, man_sur = tokens("names_first.txt"), tokens("names_surname.txt")
man_places, man_orgs, man_products = phrases("places.txt"), phrases("orgs.txt"), phrases("products.txt")
man_eng = {tok.split("=", 1)[1] for line in (lexd / "english_words.txt").read_text(encoding="utf-8").splitlines() if not line.startswith("#") and ":" in line
           for tok in line.split(":", 1)[1].split() if "=" in tok}
used = set()
tfile = manual / "transcripts/transcripts.jsonl"
if tfile.is_file():
    for line in tfile.read_text(encoding="utf-8").splitlines():
        used |= {e["surface"] for e in json.loads(line)["entities"] if e["cls"] in ("person", "place", "org", "product")}
names = yaml.safe_load((res / "names.yaml").read_text(encoding="utf-8"))["entries"]
places = yaml.safe_load((res / "places.yaml").read_text(encoding="utf-8"))["entries"]
lex = yaml.safe_load((res / "lexicon.yaml").read_text(encoding="utf-8"))
loan = yaml.safe_load((res / "loanwords.yaml").read_text(encoding="utf-8"))["words"]
man_all = man_orgs | man_products | man_places
shared = []
for e in names:
    first, last = e["dev"].split()[0], e["dev"].split()[-1]
    if e["dev"] in used:
        shared.append(("full name used in a manual transcript", e["dev"]))
    for what, v, pool in (("first name", first, man_first), ("surname", last, man_sur)):
        if v in pool:
            shared.append((f"{what} in a manual lexicon", f"{e['dev']} ({v})"))
for e in places:
    if e["dev"] in man_places or e["dev"] in used:
        shared.append(("place in the manual set", e["dev"]))
for kind in ("organization", "item_product", "event", "document_or_scheme", "media_entity"):
    for e in lex[kind]:
        if e["dev"] in man_all or e["dev"] in used:
            shared.append((f"{kind} in the manual set", e["dev"]))
for w in loan:
    if w in man_eng:
        shared.append(("English spelling in the manual list", w))
total = len(names) + len(places) + sum(len(lex[k]) for k in ("organization", "item_product", "event", "document_or_scheme", "media_entity")) + len(loan)
print(f"catalog values checked: {total} (names {len(names)}, places {len(places)}, organisations {len(lex['organization'])}, items {len(lex['item_product'])}, "
      f"events {len(lex['event'])}, documents {len(lex['document_or_scheme'])}, media {len(lex['media_entity'])}, English words {len(loan)}); "
      f"manual entity surfaces used in transcripts: {len(used)}")
from collections import Counter
for (k, n) in sorted(Counter(k for k, _ in shared).items()):
    print(f"  SHARED {k}: {n}")
for k, v in shared[:25]:
    print("   ", k, "|", v)
print("no value is shared with the manual set" if not shared else f"{len(shared)} shared value(s)")
sys.exit(1 if shared else 0)

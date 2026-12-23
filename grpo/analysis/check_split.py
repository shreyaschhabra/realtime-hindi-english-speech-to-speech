"""Checks the locked division: fingerprints, every clip placed once, no related group on two sides.
Run: python3 -I pipeline/check_split.py <manifest.jsonl>   (reads splits/draft_v1/split.tsv)"""
import csv, hashlib, json, os, sys, collections as C
here = os.path.dirname(os.path.abspath(__file__))
sp = os.path.join(here, "..", "splits", "draft_v1", "split.tsv")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ok = []
def check(name, good): ok.append(good); print("PASS" if good else "FAIL", name)
check("split fingerprint 86b4a262...", sha(sp) == "86b4a2620c8bac03cd008ee3e725810cbe590019ea7697fc40b84dc11443be72")
check("dataset index fingerprint e90123b0...", sha(sys.argv[1]) == "e90123b0cb854985ad074676455ec97d1c096c284b5a433cc24fbf1491727738")
rows = list(csv.DictReader(open(sp, encoding="utf-8"), delimiter="\t"))
man = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
ids = [r["clip_id"] for r in rows]
check("every dataset clip listed exactly once", len(ids) == len(set(ids)) == len(man) and set(ids) == {m["id"] for m in man})
n = C.Counter(r["side"] for r in rows)
check("counts train 25710, dev 784, test 729, drop 9", n == {"train": 25710, "dev": 784, "test": 729, "drop": 9})
g = C.defaultdict(set)
for r in rows:
    if r["side"] != "drop": g[r["group_id"]].add(r["side"])
check("no related group on two sides", all(len(v) == 1 for v in g.values()))
side = {r["clip_id"]: r["side"] for r in rows}
files = C.defaultdict(set); hi = C.defaultdict(set)
for m in man:
    if side[m["id"]] == "drop": continue
    for s in (m["source"] if isinstance(m["source"], list) else [m["source"]]):
        files[(s.get("corpus", "").split(",")[0], s.get("source_file"))].add(side[m["id"]])
    hi[" ".join(x["hi_text"] for x in m["sentences"])].add(side[m["id"]])
crossf = [k for k, v in files.items() if len(v) > 1 and k[1]]
crosst = [k for k, v in hi.items() if len(v) > 1]
print("info: source files appearing on more than one side:", len(crossf), crossf[:3])
print("info: identical Hindi text on more than one side:", len(crosst))
print(f"{sum(ok)} of {len(ok)} checks pass"); sys.exit(0 if all(ok) else 1)

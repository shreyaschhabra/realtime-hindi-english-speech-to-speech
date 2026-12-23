#!/usr/bin/env python3
"""Before training on ANY outside file (target text, English audio, word times): which split side are its clips on?

Usage: python3 -I pipeline/check_ids.py <split.tsv> <file: ids per line, or JSON lines with "id"> [--write-train out.txt]
Exit code 1 if the file holds dev, test, drop or unknown ids (they must not be trained on).
"""
import argparse, collections as C, csv, json, sys


def read_ids(path):
    ids = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            rec = json.loads(line) if line.startswith("{") else None
            ids.append((rec.get("id") or rec.get("clip_id")) if rec else line.split()[0])
    return ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split"); p.add_argument("file"); p.add_argument("--write-train")
    a = p.parse_args()
    side = {r["clip_id"]: r["side"] for r in csv.DictReader(open(a.split, encoding="utf-8"), delimiter="\t")}
    ids = read_ids(a.file)
    uniq = set(ids)
    n = C.Counter(side.get(i, "unknown") for i in uniq)
    print(f"rows {len(ids)}, unique {len(uniq)}, duplicates {len(ids) - len(uniq)}")
    for k in ("train", "dev", "test", "drop", "unknown"):
        print(f"  {k}: {n[k]}")
    print(f"  train clips of the split missing from this file: {sum(v == 'train' for v in side.values()) - n['train']}")
    if a.write_train:
        open(a.write_train, "w").write("".join(i + "\n" for i in sorted(uniq) if side.get(i) == "train"))
        print("train-only list written to", a.write_train)
    sys.exit(1 if len(uniq) != n["train"] else 0)


if __name__ == "__main__":
    main()

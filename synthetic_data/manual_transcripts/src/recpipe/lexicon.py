"""Loads and validates the Pipeline R lexicons in ``data/lexicons``.

Files: names_first.txt, names_surname.txt, places.txt, orgs.txt, products.txt, english_words.txt, decisive_verb_pairs.yaml,
real_brand_blocklist.txt. All are written for this pipeline and are ``unreviewed`` until a native speaker signs off (see REVIEW.md).
The loader refuses any file that breaks a rule (non-Devanagari characters, duplicates, unknown domains, too few entries,
an invented company containing a real brand), and fingerprints the whole set so a change cannot go unnoticed.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml

from recpipe.config import ConfigError
from recpipe.taxonomy import Taxonomy

DEVANAGARI_WORD = re.compile(r"^[ऀ-ॿ]+$")
DEVANAGARI_PHRASE = re.compile(r"^[ऀ-ॿ]+( [ऀ-ॿ]+)*$")
NAME_REGIONS = ("north_hindi", "west", "east", "south", "pan_india")
PLACE_REGIONS = ("north_hindi", "north_other", "west", "east", "south")
ORG_KINDS = ("public", "company")
GENDERS = ("f", "m")
FILES = ("names_first.txt", "names_surname.txt", "places.txt", "orgs.txt", "products.txt", "english_words.txt",
         "decisive_verb_pairs.yaml", "real_brand_blocklist.txt", "other_language_markers.txt", "banned_terms.txt", "VERSION")
# Guards against a truncated file; the real files are larger.
MINIMUMS = {"first_names": 500, "surnames": 250, "towns": 150, "landmarks": 15, "orgs": 200, "products": 200, "english_words": 380, "verb_pairs": 40}
MIN_ORGS_PER_DOMAIN = 3
MIN_PRODUCTS_PER_DOMAIN = 5
MIN_PAIRS_PER_DOMAIN = 2  # domain-specific pairs (a pair marked 'any' does not count)
MAX_GENDER_IMBALANCE = 0.20  # first names: female and male counts may differ by at most this share


@dataclass(frozen=True)
class FirstName:
    name: str
    gender: str
    region: str


@dataclass(frozen=True)
class Town:
    name: str
    region: str
    state: str


@dataclass(frozen=True)
class Org:
    domain: str
    kind: str
    name: str


@dataclass(frozen=True)
class VerbSide:
    gloss: str
    stems: tuple[str, ...]


@dataclass(frozen=True)
class VerbPair:
    id: str
    a: VerbSide
    b: VerbSide
    domains: tuple[str, ...]


@dataclass(frozen=True)
class Lexicons:
    version: str
    first_names: tuple[FirstName, ...]
    surnames: tuple[tuple[str, str], ...]  # (name, region)
    towns: tuple[Town, ...]
    landmarks: tuple[str, ...]
    orgs: tuple[Org, ...]
    products: tuple[tuple[str, str], ...]  # (domain, name)
    english_words: dict[str, str]  # english -> Devanagari spelling
    english_categories: dict[str, str]  # english -> category
    verb_pairs: tuple[VerbPair, ...]
    brand_blocklist: tuple[str, ...]
    other_language_markers: dict[str, str]  # word -> language
    banned_terms: tuple[str, ...]


@dataclass(frozen=True)
class LoadedLexicons:
    lexicons: Lexicons
    fingerprint: str


def _lines(path: Path) -> list[tuple[int, str]]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip() and not line.lstrip().startswith("#"):
            out.append((n, line.rstrip()))
    return out


def _dupes(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for i in items:
        if i in seen and i not in out:
            out.append(i)
        seen.add(i)
    return out


def fingerprint_of(directory: Path) -> str:
    h = hashlib.sha256()
    for name in FILES:
        h.update(name.encode())
        h.update(b"\0")
        h.update((Path(directory) / name).read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def load_lexicons(directory: Path, taxonomy: Taxonomy) -> LoadedLexicons:
    d = Path(directory)
    errors: list[str] = []
    missing = [f for f in FILES if not (d / f).is_file()]
    if missing:
        raise ConfigError(f"{d}: missing lexicon files {missing}")
    domain_ids = {x.id for x in taxonomy.domains}

    def bad(file: str, n: int, msg: str) -> None:
        errors.append(f"{file}:{n}: {msg}")

    # ---- first names
    first: list[FirstName] = []
    for n, line in _lines(d / "names_first.txt"):
        head, _, names = line.partition(":")
        parts = head.split()
        if len(parts) != 2 or parts[0] not in GENDERS or parts[1] not in NAME_REGIONS:
            bad("names_first.txt", n, f"header must be '<f|m> <region>', got {head!r}")
            continue
        for name in names.split():
            if not DEVANAGARI_WORD.match(name):
                bad("names_first.txt", n, f"name {name!r} is not plain Devanagari")
            first.append(FirstName(name, parts[0], parts[1]))
    for dup in _dupes([f"{x.gender} {x.name}" for x in first]):
        errors.append(f"names_first.txt: duplicate {dup!r}")
    # ---- surnames
    surnames: list[tuple[str, str]] = []
    for n, line in _lines(d / "names_surname.txt"):
        region, _, names = line.partition(":")
        if region.strip() not in NAME_REGIONS:
            bad("names_surname.txt", n, f"unknown region {region!r}")
            continue
        for name in names.split():
            if not DEVANAGARI_WORD.match(name):
                bad("names_surname.txt", n, f"surname {name!r} is not plain Devanagari")
            surnames.append((name, region.strip()))
    for dup in _dupes([s for s, _ in surnames]):
        errors.append(f"names_surname.txt: duplicate {dup!r}")
    # ---- places
    towns: list[Town] = []
    landmarks: list[str] = []
    for n, line in _lines(d / "places.txt"):
        if line.startswith("town"):
            parts = [p.strip() for p in line.split("|", 2)]
            if len(parts) != 3 or parts[1] not in PLACE_REGIONS:
                bad("places.txt", n, f"bad town line header {line[:40]!r}")
                continue
            state, _, names = parts[2].partition(":")
            for name in [x.strip() for x in names.split(",") if x.strip()]:
                if not DEVANAGARI_PHRASE.match(name):
                    bad("places.txt", n, f"town {name!r} is not plain Devanagari")
                towns.append(Town(name, parts[1], state.strip()))
        elif line.startswith("landmark"):
            for name in [x.strip() for x in line.partition(":")[2].split(",") if x.strip()]:
                if not DEVANAGARI_PHRASE.match(name):
                    bad("places.txt", n, f"landmark {name!r} is not plain Devanagari")
                landmarks.append(name)
        else:
            bad("places.txt", n, "line must start with 'town' or 'landmark'")
    for dup in _dupes([t.name for t in towns]):
        errors.append(f"places.txt: duplicate town {dup!r}")
    for dup in _dupes(landmarks):
        errors.append(f"places.txt: duplicate landmark {dup!r}")
    # ---- organisations
    orgs: list[Org] = []
    for n, line in _lines(d / "orgs.txt"):
        head, _, names = line.partition(":")
        parts = [p.strip() for p in head.split("|")]
        if len(parts) != 2 or parts[0] not in domain_ids or parts[1] not in ORG_KINDS:
            bad("orgs.txt", n, f"header must be '<domain_id> | public|company' with a known domain, got {head!r}")
            continue
        for name in [x.strip() for x in names.split(",") if x.strip()]:
            if not DEVANAGARI_PHRASE.match(name):
                bad("orgs.txt", n, f"organisation {name!r} is not plain Devanagari")
            orgs.append(Org(parts[0], parts[1], name))
    for dup in _dupes([o.name for o in orgs]):
        errors.append(f"orgs.txt: duplicate organisation {dup!r}")
    for dom in sorted(domain_ids):
        if sum(o.domain == dom for o in orgs) < MIN_ORGS_PER_DOMAIN:
            errors.append(f"orgs.txt: domain {dom} has fewer than {MIN_ORGS_PER_DOMAIN} organisations")
    # ---- products
    products: list[tuple[str, str]] = []
    for n, line in _lines(d / "products.txt"):
        head, _, names = line.partition(":")
        dom = head.strip()
        if dom not in domain_ids:
            bad("products.txt", n, f"unknown domain {dom!r}")
            continue
        for name in [x.strip() for x in names.split(",") if x.strip()]:
            if not DEVANAGARI_PHRASE.match(name):
                bad("products.txt", n, f"product {name!r} is not plain Devanagari")
            products.append((dom, name))
    for dup in _dupes([f"{a}/{b}" for a, b in products]):
        errors.append(f"products.txt: duplicate product {dup!r}")
    for dom in sorted(domain_ids):
        if sum(p[0] == dom for p in products) < MIN_PRODUCTS_PER_DOMAIN:
            errors.append(f"products.txt: domain {dom} has fewer than {MIN_PRODUCTS_PER_DOMAIN} products")
    # ---- English words
    english: dict[str, str] = {}
    categories: dict[str, str] = {}
    for n, line in _lines(d / "english_words.txt"):
        category, _, rest = line.partition(":")
        for item in rest.split():
            en, eq, hi = item.partition("=")
            if not eq or not re.fullmatch(r"[a-z]+", en) or not DEVANAGARI_WORD.match(hi):
                bad("english_words.txt", n, f"entry {item!r} must be latinword=देवनागरी (one word each side)")
                continue
            if en in english and english[en] != hi:
                bad("english_words.txt", n, f"{en!r} has two spellings: {english[en]!r} and {hi!r}")
            english.setdefault(en, hi)
            categories.setdefault(en, category.strip())
    # ---- verb pairs
    pairs: list[VerbPair] = []
    raw = yaml.safe_load((d / "decisive_verb_pairs.yaml").read_text(encoding="utf-8")) or {}
    for p in raw.get("pairs", []):
        try:
            pair = VerbPair(p["id"], VerbSide(p["a"]["gloss"], tuple(p["a"]["stems"])), VerbSide(p["b"]["gloss"], tuple(p["b"]["stems"])),
                            tuple(p["domains"]))
        except (KeyError, TypeError) as exc:
            errors.append(f"decisive_verb_pairs.yaml: malformed pair {p!r} ({exc})")
            continue
        for side in (pair.a, pair.b):
            for stem in side.stems:
                if not DEVANAGARI_PHRASE.match(stem):
                    errors.append(f"decisive_verb_pairs.yaml: {pair.id}: stem {stem!r} is not plain Devanagari")
        for dom in pair.domains:
            if dom != "any" and dom not in domain_ids:
                errors.append(f"decisive_verb_pairs.yaml: {pair.id}: unknown domain {dom!r}")
        pairs.append(pair)
    for dup in _dupes([p.id for p in pairs]):
        errors.append(f"decisive_verb_pairs.yaml: duplicate id {dup!r}")
    per_domain: dict[str, int] = defaultdict(int)
    for p in pairs:
        for dom in set(p.domains) - {"any"}:
            per_domain[dom] += 1
    for dom in sorted(domain_ids):
        if per_domain[dom] < MIN_PAIRS_PER_DOMAIN:
            errors.append(f"decisive_verb_pairs.yaml: domain {dom} has {per_domain[dom]} domain-specific pair(s), needs {MIN_PAIRS_PER_DOMAIN}")
    for p in pairs:
        for sa in p.a.stems:
            for sb in p.b.stems:
                if sa.startswith(sb) or sb.startswith(sa):
                    errors.append(f"decisive_verb_pairs.yaml: {p.id}: stems {sa!r} and {sb!r} overlap at the start of a word")
    # ---- brand blocklist and the invented-company rule
    blocklist = tuple(s.strip() for _, s in _lines(d / "real_brand_blocklist.txt"))
    for o in orgs:
        if o.kind == "company":
            for brand in blocklist:
                if brand.lower() in o.name.lower():
                    errors.append(f"orgs.txt: invented company {o.name!r} contains the real brand {brand!r}")
    # ---- words that fail the language-purity and safety checks
    markers: dict[str, str] = {}
    for n, line in _lines(d / "other_language_markers.txt"):
        language, _, words = line.partition(":")
        for word in words.split():
            if not DEVANAGARI_WORD.match(word):
                bad("other_language_markers.txt", n, f"marker {word!r} is not plain Devanagari")
            if word in markers:
                bad("other_language_markers.txt", n, f"duplicate marker {word!r}")
            markers[word] = language.strip()
    if not markers:
        errors.append("other_language_markers.txt: no markers")
    banned = tuple(w for _, line in _lines(d / "banned_terms.txt") for w in line.split())
    for word in banned:
        if not DEVANAGARI_WORD.match(word):
            errors.append(f"banned_terms.txt: {word!r} is not plain Devanagari")
    # ---- sizes and balance
    counts = {"first_names": len(first), "surnames": len(surnames), "towns": len(towns), "landmarks": len(landmarks), "orgs": len(orgs),
              "products": len(products), "english_words": len(english), "verb_pairs": len(pairs)}
    for key, minimum in MINIMUMS.items():
        if counts[key] < minimum:
            errors.append(f"{key}: {counts[key]} entries, expected at least {minimum}")
    f_n, m_n = sum(x.gender == "f" for x in first), sum(x.gender == "m" for x in first)
    if f_n and m_n and abs(f_n - m_n) / max(f_n, m_n) > MAX_GENDER_IMBALANCE:
        errors.append(f"names_first.txt: {f_n} female and {m_n} male names differ by more than {MAX_GENDER_IMBALANCE:.0%}")
    if errors:
        raise ConfigError(f"{d}: {len(errors)} problem(s)\n  " + "\n  ".join(errors[:60]) + ("\n  ..." if len(errors) > 60 else ""))
    version = (d / "VERSION").read_text(encoding="utf-8").strip()
    lex = Lexicons(version, tuple(first), tuple(surnames), tuple(towns), tuple(landmarks), tuple(orgs), tuple(products), english, categories,
                   tuple(pairs), blocklist, markers, banned)
    return LoadedLexicons(lex, fingerprint_of(d))


def summary(lex: Lexicons) -> dict[str, int]:
    by_region: dict[str, int] = defaultdict(int)
    for t in lex.towns:
        by_region[t.region] += 1
    return {"first_names": len(lex.first_names), "surnames": len(lex.surnames), "towns": len(lex.towns), "landmarks": len(lex.landmarks),
            "orgs": len(lex.orgs), "products": len(lex.products), "english_words": len(lex.english_words), "verb_pairs": len(lex.verb_pairs)}

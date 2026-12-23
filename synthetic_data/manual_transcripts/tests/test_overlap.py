import hashlib
from pathlib import Path

import numpy as np
import pytest

from recpipe.config import load_config
from recpipe.overlap import OverlapIndex, build_index, check_item, digit_runs, ngrams, template_report

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "tests" / "fixtures" / "pipeline_5clip.yaml").pipeline


A = "मैंने कल पच्चीस हज़ार रुपये ट्रांसफर किए थे लेकिन अभी तक पैसे नहीं पहुँचे हैं। कृपया जल्दी बताइए कि पैसे कब तक आएँगे।"
B = "मेरा बिजली का बिल बहुत ज़्यादा आया है और मीटर ठीक से काम नहीं कर रहा है। कृपया किसी को भेजकर जाँच करवाइए।"


class WordHashEmbedder:
    """A tiny deterministic embedder for tests: texts that share words are close."""

    def encode(self, texts):
        out = []
        for t in texts:
            v = np.zeros(64)
            for w in t.split():
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
            out.append(v)
        return out


def test_ngrams_and_digit_runs():
    assert len(ngrams(["क", "ख", "ग", "घ", "च", "छ", "ज"], 6)) == 2 and ngrams(["क", "ख"], 6) == set()
    assert digit_runs("मेरा नंबर नौ आठ सात छह पाँच चार तीन है।") == {"नौ आठ सात छह पाँच चार तीन"}
    assert digit_runs("नौ आठ सात है।") == set()


def test_an_item_never_overlaps_itself_and_unrelated_texts_do_not_overlap():
    idx = build_index([("a", A, "recording", "banking_payments", "s1"), ("b", B, "recording", "utilities_bills", "s2")])
    assert idx.ngram_share("a") == (0.0, None) and idx.repeated_sentences("a") == [] and idx.shared_digit_runs("a") == []


def test_a_copied_text_is_found_by_ngram_sentence_and_source(cfg):
    idx = build_index([("rec", A, "recording", "banking_payments", "s1"), ("syn", A, "synthetic_batch", None, None)])
    share, other = idx.ngram_share("rec")
    assert share == 1.0 and other == "syn"
    assert idx.ngram_share("rec", source_prefix="recording") == (0.0, None)
    assert len(idx.repeated_sentences("rec", source_prefix="synthetic")) == 2
    codes = {i.code for i in check_item(idx, "rec", cfg)}
    assert {"overlap_ngram", "overlap_sentence"} <= codes


def test_a_partial_copy_is_measured_as_a_share(cfg):
    base = "मैंने कल पच्चीस हज़ार रुपये ट्रांसफर किए थे लेकिन अभी तक पैसे नहीं पहुँचे हैं।"
    mixed = base + " आज मौसम बहुत अच्छा है और हम घूमने जाएँगे इसलिए छुट्टी चाहिए।"
    idx = build_index([("rec", mixed, "recording", None, None), ("syn", base, "synthetic", None, None)])
    share, _ = idx.ngram_share("rec")
    assert 0.3 < share < 0.7


def test_a_shared_spoken_digit_string_with_synthetic_text_is_an_error_but_within_the_set_a_warning(cfg):
    num = "नौ आठ सात छह पाँच चार तीन दो"
    idx = build_index([("rec1", f"मेरा नंबर {num} है।", "recording", None, None), ("syn1", f"आपका नंबर {num} है।", "synthetic_batch", None, None),
                       ("rec2", f"खाता नंबर {num} लिखिए।", "recording", None, None)])
    issues = check_item(idx, "rec1", cfg)
    kinds = {(i.code, i.severity) for i in issues}
    assert ("overlap_digits", "error") in kinds and ("overlap_digits", "warning") in kinds
    only_internal = build_index([("rec1", f"मेरा नंबर {num} है।", "recording", None, None), ("rec2", f"खाता नंबर {num} लिखिए।", "recording", None, None)])
    got = {(i.code, i.severity) for i in check_item(only_internal, "rec1", cfg)}
    assert ("overlap_digits", "warning") in got and ("overlap_digits", "error") not in got  # sharing the run also shares 6-word runs


def test_cosine_limits_apply_per_group(cfg):
    emb = WordHashEmbedder()
    near = A + " धन्यवाद।"
    idx = build_index([("r1", A, "recording", "banking_payments", "s1"), ("r2", near, "recording", "banking_payments", "s1"),
                       ("r3", near, "recording", "banking_payments", "s9"), ("r4", near, "recording", "utilities_bills", "s7"),
                       ("syn", near, "synthetic_batch", None, None)], emb)
    codes = {i.code for i in check_item(idx, "r1", cfg)}
    assert {"overlap_cosine_domain", "overlap_cosine_sibling", "overlap_cosine_synthetic"} <= codes
    far = build_index([("r1", A, "recording", "banking_payments", "s1"), ("r2", B, "recording", "banking_payments", "s1")], emb)
    assert not {i.code for i in check_item(far, "r1", cfg) if i.code.startswith("overlap_cosine")}


def test_a_shared_planned_value_is_not_counted_as_copying(cfg):
    """Two clips of one scenario may share a planned value; the wording around it decides whether they are alike."""
    phone = "नौ आठ सात छह पाँच चार तीन दो एक शून्य"
    a = f"मेरे घर के पास दुकान है। मेरा फोन नंबर {phone} है, इसी पर बताइए।"
    b = f"सुबह से इंतज़ार कर रहा हूँ। कृपया फोन नंबर {phone} पर कॉल कीजिए, जल्दी।"
    raw = build_index([("a", a, "recording", None, None), ("b", b, "recording", None, None)])
    idx = OverlapIndex()
    idx.add("a", a, "recording", entity_surfaces=[phone])
    idx.add("b", b, "recording", entity_surfaces=[phone])
    assert raw.ngram_share("a")[0] > 0.3 and idx.ngram_share("a") == (0.0, None)
    assert idx.shared_digit_runs("a", source_prefix="recording") == [phone]  # digit strings are still compared on the raw text


def test_remove_takes_an_item_out_of_every_index():
    idx = build_index([("a", A, "recording", None, None), ("b", A, "recording", None, None)])
    assert idx.ngram_share("a")[0] == 1.0
    idx.remove("b")
    assert len(idx) == 1 and idx.ngram_share("a") == (0.0, None) and idx.repeated_sentences("a") == []


def test_nearest_respects_group_filters_and_missing_vectors():
    emb = WordHashEmbedder()
    idx = build_index([("a", A, "recording", "d1", "s1"), ("b", A, "recording", "d2", "s2")], emb)
    assert idx.nearest("a", same_domain=True) == (0.0, None) and idx.nearest("a")[1] == "b"
    plain = build_index([("a", A, "recording", "d1", "s1"), ("b", A, "recording", "d1", "s1")])
    assert plain.nearest("a") == (0.0, None)


def test_duplicate_ids_are_refused():
    idx = OverlapIndex()
    idx.add("a", A, "recording")
    with pytest.raises(ValueError, match="already in the index"):
        idx.add("a", B, "recording")


def test_template_report_finds_repeated_openers_phrases_and_overused_names(cfg):
    texts = {f"c{i}": "नमस्ते मैं आपसे बात करना चाहता हूँ कि मेरा अकाउंट बंद हो गया है।" for i in range(30)}
    texts["other"] = B
    ents = {f"c{i}": [("person", "रमेश यादव"), ("org", "नवजीवन बैंक")] for i in range(30)}
    ents["other"] = [("person", "सुनीता शर्मा"), ("org", "उजाला पावर वितरण कंपनी")]
    r = template_report(texts, ents, cfg)
    assert r["clips"] == 31 and r["openers_over_cap"][0][1] == 30 and r["phrases_over_cap"] and r["names_over_cap"] == [("रमेश यादव", 30)]
    assert r["distinct_openers"] == 2


def test_template_report_is_quiet_for_a_varied_batch(cfg):
    texts = {f"c{i}": f"शब्द{i} और{i} बात{i} नई{i} कुछ{i} खास{i} है{i}।" for i in range(40)}
    ents = {k: [("person", f"नाम{i}")] for i, k in enumerate(texts)}
    r = template_report(texts, ents, cfg)
    assert not r["openers_over_cap"] and not r["phrases_over_cap"] and not r["names_over_cap"] and not r["org_or_place_over_cap"]

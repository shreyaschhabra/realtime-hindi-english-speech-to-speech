"""Hindi agreement diagnostics over UD dependencies/features, without word lists.

Stanza supplies the learned parse; the checks below are deterministic. Missing
features and unsupported constructions abstain. Findings are advisory until
precision has been established on independent Hindi/Hinglish speech examples.
No network or model download is performed by this module.
"""
from pathlib import Path
import threading


def features(raw):
    if isinstance(raw, dict):
        return raw
    return dict(part.split("=", 1) for part in (raw or "").split("|") if "=" in part)


def agreement_findings(words, speaker_gender=None):
    """Return disagreements with token/dependency evidence, not lexical patterns."""
    by_id = {w["id"]: w for w in words}
    findings = []
    for word in words:
        head = by_id.get(word.get("head"))
        if not head:
            continue
        wf, hf = features(word.get("feats")), features(head.get("feats"))
        if word.get("deprel") == "amod" and word.get("upos") == "ADJ" and head.get("upos") in {"NOUN", "PROPN"}:
            # Compare only explicitly tagged, same-case agreement. Invariant or
            # unanalysed adjectives have no comparable features and abstain.
            if wf.get("Case") and wf.get("Case") == hf.get("Case"):
                for feature in ("Gender", "Number"):
                    if wf.get(feature) and hf.get(feature) and wf[feature] != hf[feature]:
                        findings.append({"rule": "modifier_agreement", "feature": feature,
                            "dependent": word["text"], "head": head["text"],
                            "dependent_value": wf[feature], "head_value": hf[feature]})
        expected = {"female": "Fem", "male": "Masc"}.get(speaker_gender)
        # An ergative/oblique subject need not control predicate agreement.
        # Plural first person may be a group; passive subjects are excluded.
        if (expected and word.get("deprel") == "nsubj" and word.get("upos") == "PRON"
                and wf.get("Person") == "1" and wf.get("Number") == "Sing"
                and wf.get("Case") == "Nom" and head.get("upos") == "VERB"
                and hf.get("Voice") != "Pass" and hf.get("Gender") in {"Fem", "Masc"}
                and hf["Gender"] != expected):
            findings.append({"rule": "speaker_predicate_agreement", "feature": "Gender",
                "dependent": head["text"], "head": word["text"],
                "dependent_value": hf["Gender"], "head_value": expected})
    return findings


class GrammarAnalyzer:
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.pipeline = None
        self.lock = threading.Lock()

    def __call__(self, text, speaker_gender=None):
        if not (self.model_dir / "resources.json").exists():
            return {"available": False, "detail": "Hindi parser models are not installed; grammar not assessed", "findings": []}
        required = [self.model_dir / "hi" / name / "hdtb_nocharlm.pt" for name in ("tokenize", "pos", "lemma", "depparse")]
        if any(not path.is_file() for path in required):
            return {"available": False, "detail": "Hindi parser weights are missing; grammar not assessed", "findings": []}
        with self.lock:
            if self.pipeline is None:
                try:
                    import stanza
                    self.pipeline = stanza.Pipeline("hi", dir=str(self.model_dir),
                        processors="tokenize,pos,lemma,depparse", package="default_fast", use_gpu=False,
                        download_method=None, verbose=False)
                except (ImportError, OSError, FileNotFoundError) as exc:
                    return {"available": False, "detail": str(exc), "findings": []}
            doc = self.pipeline(text)
        findings = []
        for sentence_index, sentence in enumerate(doc.sentences):
            words = [{"id": w.id, "text": w.text, "upos": w.upos, "feats": w.feats,
                      "head": w.head, "deprel": w.deprel} for w in sentence.words]
            findings.extend({"sentence": sentence_index + 1, **f} for f in agreement_findings(words, speaker_gender))
        return {"available": True, "findings": findings,
                "detail": "Dependency/morphology diagnostics; uncalibrated, not a complete grammar verdict"}

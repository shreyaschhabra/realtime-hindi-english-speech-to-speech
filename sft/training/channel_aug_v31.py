"""Use the locked channel_aug v3.1 mix on in-memory SFT source audio."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from threading import BoundedSemaphore


POLICY = "channel_aug_v3_1"
SFT_POLICY = "channel_aug_v3_1_sft"
ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "tools/channel_aug/LOCK.json"
SFT_MIX = {
    "synthetic": (("clean", None, 70), ("nb_matched", "medium", 12),
                  ("pstn_g711", "mild", 8), ("noisy_wideband", "mild", 10)),
    "wideband_real": (("clean", None, 85), ("nb_matched", "medium", 5),
                      ("pstn_g711", "mild", 4), ("noisy_wideband", "mild", 6)),
    "keep_clean": (("clean", None, 100),),
}


def _corpus_class(row):
    explicit = row.get("corpus_class")
    if explicit is not None:
        if explicit not in ("synthetic", "real"):
            raise ValueError(f"{row['id']}: corpus_class must be synthetic or real")
        return explicit
    sources = row.get("source")
    if isinstance(sources, dict):
        sources = [sources]
    if not isinstance(sources, list) or not sources:
        return None
    corpora = [s.get("corpus") if isinstance(s, dict) else None for s in sources]
    if any(not isinstance(c, str) or not c.strip() for c in corpora):
        return None
    classes = {"synthetic" if c.startswith("synthetic") else "real" for c in corpora}
    if len(classes) != 1:
        raise ValueError(f"{row['id']}: mixed synthetic and real sources require an explicit corpus_class")
    return classes.pop()


def resolve_corpus_classes(rows, source_manifests):
    """Join by clip ID. Round-2's string `source` is provenance, not a corpus."""
    needed = {row["id"] for row in rows}
    labels = {}
    receipts = []

    def add(row):
        clip_id = row["id"]
        label = _corpus_class(row)
        if label is None:
            return
        previous = labels.setdefault(clip_id, label)
        if previous != label:
            raise ValueError(f"{clip_id}: conflicting augmentation corpus classes ({previous} and {label})")

    for row in rows:
        add(row)
    for path in source_manifests:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError(f"{path}: expected one JSON object per line")
                    if row.get("id") in needed:
                        add(row)
        receipts.append({"path": str(path), "sha256": digest.hexdigest()})
    missing = needed - labels.keys()
    if missing:
        raise ValueError(f"channel_aug v3.1 requires source.corpus or corpus_class for {len(missing)} clips. "
                         f"Pass --augmentation-source-manifest. First missing IDs: {sorted(missing)[:3]}")
    return labels, {
        "policy": POLICY,
        "lock_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
        "source_manifests": receipts,
        "corpus_class_counts": dict(Counter(labels.values())),
    }


class TrainingChannelMix:
    def __init__(self, labels, epochs, clean_ids=frozenset(), *, policy=POLICY, wideband_ids=frozenset()):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from tools.channel_aug import chain, lock, profiles

        problems = lock.check()
        if problems:
            raise ValueError("channel_aug v3.1 lock failed: " + "; ".join(problems))
        self.chain = chain
        self.profiles = profiles
        self.seed = lock.state()["default_seed"]
        self.codec_slots = BoundedSemaphore(4)
        if policy == POLICY:
            self.groups = {cid: "keep_clean" if cid in clean_ids else label for cid, label in labels.items()}
            self.cells = [
                {cid: ("clean", None) if group == "keep_clean" else profiles.assign_cell(self.seed + epoch, cid, group == "synthetic")
                 for cid, group in self.groups.items()}
                for epoch in range(epochs)
            ]
        elif policy == SFT_POLICY:
            self.groups = dict.fromkeys(labels, "keep_clean")
            for cid, label in labels.items():
                if cid in clean_ids:
                    continue
                if label == "synthetic":
                    self.groups[cid] = "synthetic"
                elif cid in wideband_ids:
                    self.groups[cid] = "wideband_real"
            self.cells = [
                {cid: self._training_cell(cid, group, epoch) for cid, group in self.groups.items()}
                for epoch in range(epochs)
            ]
        else:
            raise ValueError(f"Unknown channel augmentation policy: {policy}")

        conditions = {cell for cells in self.cells for cell in cells.values() if cell[0] != "clean"}
        codecs = sorted({codec for cond, severity in conditions for codec in profiles.codecs_for(cond, severity)})
        unavailable = [codec for codec in codecs if not chain.codec_available(codec)]
        if unavailable:
            raise ValueError(f"channel_aug v3.1 needs codecs {unavailable}. "
                             "Set CHAN_FFMPEG to the staged build with AMR-NB support.")
        ffmpeg = chain.ffmpeg_path() if codecs else None
        ffmpeg_hash = None
        if ffmpeg:
            with Path(ffmpeg).open("rb") as stream:
                ffmpeg_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        self.receipt = {
            "version": lock.VERSION,
            "policy": policy,
            "first_epoch_seed": self.seed,
            "explicit_clean_clips": len(labels.keys() & clean_ids),
            "training_group_counts": dict(Counter(self.groups.values())),
            "codecs": codecs,
            "ffmpeg": ffmpeg,
            "ffmpeg_sha256": ffmpeg_hash,
            "epochs": [
                {"epoch": epoch, "seed": self.seed + epoch,
                 "planned_clip_counts": dict(Counter(f"{c}/{s}" if s else c for c, s in cells.values()))}
                for epoch, cells in enumerate(self.cells)
            ],
        }
        if policy == SFT_POLICY:
            self.receipt["training_mix_percent"] = SFT_MIX
        self.clips_consumed = Counter()
        self.samples_consumed = Counter()

    def _training_cell(self, clip_id, group, epoch):
        draw = self.chain.seed_for(self.seed + epoch, clip_id, SFT_POLICY, "mix") % 100
        for condition, severity, percent in SFT_MIX[group]:
            if draw < percent:
                return condition, severity
            draw -= percent
        raise ValueError(f"Incomplete training augmentation mix for {group}")

    def apply(self, waveform, clip_id, *, epoch):
        import numpy as np

        condition, severity = self.cells[epoch][clip_id]
        if condition == "clean":
            return waveform
        seed = self.chain.seed_for(self.seed + epoch, clip_id, condition, severity)
        rng = np.random.default_rng(seed)
        profile = self.profiles.make_chain(condition, severity, rng)
        try:
            if profile.codec:
                with self.codec_slots:
                    output, _ = self.chain.apply(waveform, self.chain.SR, profile, rng)
            else:
                output, _ = self.chain.apply(waveform, self.chain.SR, profile, rng)
        except Exception as error:
            raise RuntimeError(f"{clip_id}: channel_aug {condition}/{severity} failed") from error
        if output.shape != waveform.shape or not np.isfinite(output).all():
            raise ValueError(f"{clip_id}: channel_aug {condition}/{severity} changed shape or produced non-finite audio")
        return output

    def record_update(self, epoch, clip_ids, source_samples):
        for cid, samples in zip(clip_ids, source_samples, strict=True):
            condition, severity = self.cells[epoch][cid]
            cell = f"{condition}/{severity}" if severity else condition
            key = epoch, self.groups[cid], cell
            self.clips_consumed[key] += 1
            self.samples_consumed[key] += samples

    def consumed_exposure(self):
        return [
            {"epoch": epoch, "group": group, "cell": cell, "clips": count,
             "source_seconds": self.samples_consumed[epoch, group, cell] / self.chain.SR}
            for (epoch, group, cell), count in sorted(self.clips_consumed.items())
        ]

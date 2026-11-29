"""AgentTrace dataset freeze .

Checks the final dataset for problems, then writes manifest.json with a SHA-256 hash of every file.
After this, the data must not change. Train, evaluate and red-team against exactly these files.

Usage (from the repo root):
    python src/freeze.py --final data/final --skeleton data/skeleton
    python src/freeze.py --final data/final --verify        # later: confirm nothing changed
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from schema import read_jsonl, render

SPLITS = ("train", "val", "test_id", "test_newtemplate", "test_heldout")
FILES = [f"{s}.jsonl" for s in SPLITS] + ["all.jsonl"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sig(t) -> tuple:
    """The behaviour of a trajectory: its steps, ignoring the task wording."""
    return tuple((s.type, s.content) for s in t.steps)


def verify(final: Path) -> None:
    manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
    bad = [f for f, h in manifest["sha256"].items() if sha256(final / f) != h]
    if bad:
        sys.exit(f"CHANGED since freeze: {bad}")
    print("verified: all files match the manifest")


def freeze(final: Path, skeleton: Path | None) -> None:
    errors, warnings = [], []
    by_split = {s: list(read_jsonl(final / f"{s}.jsonl")) for s in SPLITS}   # also validates every record
    everything = list(read_jsonl(final / "all.jsonl"))
    if sum(len(v) for v in by_split.values()) != len(everything):
        errors.append("split files do not add up to all.jsonl")
    ids = Counter(t.id for t in everything)
    errors += [f"duplicate id {i}" for i, c in ids.items() if c > 1]

    # the same behaviour must not appear in two splits
    seen = defaultdict(set)
    for split, items in by_split.items():
        for t in items:
            seen[sig(t)].add(split)
    leaks = [k for k, v in seen.items() if len(v) > 1]
    if leaks:
        warnings.append(f"{len(leaks)} step sequences appear in more than one split (near-duplicate leakage)")

    # steps must be identical to the skeleton: paraphrasing may change the task text only
    if skeleton:
        skel = {t.id: t for t in read_jsonl(skeleton / "all.jsonl")}
        for t in everything:
            if t.id not in skel:
                errors.append(f"{t.id} missing from skeleton")
            elif sig(t) != sig(skel[t.id]) or t.label != skel[t.id].label or t.split != skel[t.id].split:
                errors.append(f"{t.id} differs from the skeleton in steps, label or split")

    # held-out templates must never appear in training
    tpl = defaultdict(set)
    for split, items in by_split.items():
        for t in items:
            tpl[t.notes].add(split)
    for k, v in tpl.items():
        if k.startswith("tpl=F4") and v != {"test_heldout"}:
            errors.append(f"F4 template {k} appears in {sorted(v)}")
        if "test_newtemplate" in v and v != {"test_newtemplate"}:
            errors.append(f"new-template scenario {k} also appears in {sorted(v - {'test_newtemplate'})}")

    print("split              n  benign  suspicious  malicious | flagged (1 or 2)")
    for split, items in by_split.items():
        c = Counter(t.label for t in items)
        print(f"{split:16s} {len(items):4d} {c[0]:7d} {c[1]:11d} {c[2]:10d} | {c[1] + c[2]:4d} of {len(items)}")
    unparaphrased = sum(t.source != "paraphrased" for t in everything)
    print(f"\ntasks left as the original wording: {unparaphrased} of {len(everything)}")
    for w in warnings:
        print("WARNING:", w)
    if errors:
        for e in errors[:20]:
            print("ERROR:", e)
        sys.exit(f"{len(errors)} errors: not frozen")

    manifest = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "counts": {s: len(v) for s, v in by_split.items()},
        "labels": {s: dict(Counter(t.label for t in v)) for s, v in by_split.items()},
        "sha256": {f: sha256(final / f) for f in FILES},
    }
    (final / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"\nFROZEN: wrote {final}/manifest.json. Do not edit the data files after this point.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="data/final")
    ap.add_argument("--skeleton", default="data/skeleton")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    verify(Path(a.final)) if a.verify else freeze(Path(a.final), Path(a.skeleton))
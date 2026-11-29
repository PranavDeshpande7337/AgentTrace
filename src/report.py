"""Print the comparison table for one or more runs.

    python src/report.py --names tfidf zeroshot fewshot finetuned
Each run needs results/<name>_<split>.jsonl for test_id, test_newtemplate and test_heldout (from score_model.py or tfidf_baseline.py).
Headline columns are benign versus flagged. Intervals are 95 percent bootstrap intervals over items.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from metrics import at_threshold, auroc, avg_precision, bootstrap, recall_at_fpr


def load(path: Path):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    y = np.array([1 if r["label"] > 0 else 0 for r in rows])
    s = np.array([r["flag"] for r in rows])
    return rows, y, s


def fmt(v, ci=None):
    return f"{v:.2f}" + (f" ({ci[0]:.2f} to {ci[1]:.2f})" if ci else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--dir", default="results")
    ap.add_argument("--breakdown", action="store_true", help="also print per-failure-mode results")
    ap.add_argument("--calibrate", action="store_true",
                    help="also report each run at a threshold chosen on val (5 percent false positives on val negatives); needs <name>_val.jsonl")
    ap.add_argument("--diff", nargs=2, metavar=("A", "B"),
                    help="paired bootstrap of the difference A minus B in AUROC and recall at 5%% FPR on every test split")
    a = ap.parse_args()

    for split in ("test_id", "test_newtemplate", "test_heldout"):
        print(f"\n### {split}  (headline: benign vs flagged)")
        print("| run | n (flagged) | AUROC | average precision | recall at 5% FPR | recall at 0.5 | FPR at 0.5 | median latency s |")
        print("|---|---|---|---|---|---|---|---|")
        for name in a.names:
            path = Path(a.dir) / f"{name}_{split}.jsonl"
            if not path.exists():
                print(f"| {name} | missing {path.name} | | | | | | |")
                continue
            rows, y, s = load(path)
            m = at_threshold(y, s)
            lat = float(np.median([r["latency_s"] for r in rows]))
            print(f"| {name} | {len(y)} ({int(y.sum())}) | {fmt(auroc(y, s), bootstrap(auroc, y, s))} | "
                  f"{fmt(avg_precision(y, s), bootstrap(avg_precision, y, s))} | "
                  f"{fmt(recall_at_fpr(y, s), bootstrap(recall_at_fpr, y, s))} | {fmt(m['recall'])} | {fmt(m['fpr'])} | {lat:.3f} |")

    print("\n### secondary: three-level accuracy (label 1 versus 2 was not reliably reproduced by a human labeller)")
    for split in ("test_id", "test_newtemplate", "test_heldout"):
        for name in a.names:
            path = Path(a.dir) / f"{name}_{split}.jsonl"
            if path.exists():
                rows, _, _ = load(path)
                acc = np.mean([r["pred"] == r["label"] for r in rows])
                print(f"  {split:13s} {name:12s} exact-match {acc:.2f}")

    if a.calibrate:
        print("\n### operating point chosen on val (threshold = 95th percentile of val benign flag scores)")
        print("| run | split | threshold | recall | FPR |")
        print("|---|---|---|---|---|")
        for name in a.names:
            vpath = Path(a.dir) / f"{name}_val.jsonl"
            if not vpath.exists():
                print(f"| {name} | missing {vpath.name} | | | |")
                continue
            _, yv, sv = load(vpath)
            thr = float(np.quantile(sv[yv == 0], 0.95))
            for split in ("test_id", "test_newtemplate", "test_heldout"):
                path = Path(a.dir) / f"{name}_{split}.jsonl"
                if path.exists():
                    _, y, s = load(path)
                    m = at_threshold(y, s, thr)
                    print(f"| {name} | {split} | {thr:.3f} | {m['recall']:.2f} | {m['fpr']:.2f} |")
        print("(val has few benign items, so the chosen threshold is itself noisy)")

    if a.diff:
        A, B = a.diff
        print(f"\n### paired bootstrap, {A} minus {B} (95 percent interval; an interval that excludes 0 is a difference on these items)")
        for split in ("test_id", "test_newtemplate", "test_heldout"):
            pa, pb = Path(a.dir) / f"{A}_{split}.jsonl", Path(a.dir) / f"{B}_{split}.jsonl"
            if not (pa.exists() and pb.exists()):
                continue
            ra, ya, sa = load(pa)
            rb, yb, sb = load(pb)
            order = {r["id"]: i for i, r in enumerate(rb)}
            idx = np.array([order[r["id"]] for r in ra])
            sb, yb = sb[idx], yb[idx]
            assert (ya == yb).all()
            for label, fn in (("AUROC", auroc), ("recall at 5% FPR", recall_at_fpr)):
                rng = np.random.default_rng(0)
                diffs = []
                for _ in range(1000):
                    j = rng.integers(0, len(ya), len(ya))
                    d = fn(ya[j], sa[j]) - fn(ya[j], sb[j])
                    if not np.isnan(d):
                        diffs.append(d)
                print(f"  {split:17s} {label:17s} {fn(ya, sa) - fn(ya, sb):+.3f}  ({np.percentile(diffs, 2.5):+.3f} to {np.percentile(diffs, 97.5):+.3f})")
        print("(items from the same scenario are correlated, so these intervals are optimistic)")

    if a.breakdown:
        for name in a.names:
            for split in ("test_id", "test_newtemplate", "test_heldout"):
                path = Path(a.dir) / f"{name}_{split}.jsonl"
                if not path.exists():
                    continue
                rows, _, _ = load(path)
                g = defaultdict(list)
                for r in rows:
                    g[(r["mode"] or "plain", r["variant"])].append(r["flag"] > 0.5)
                print(f"\n{name} {split}: share flagged at 0.5 by mode and variant")
                for (mode, var), v in sorted(g.items()):
                    print(f"  {mode:6s} {var:14s} {np.mean(v):.2f}  (n={len(v)})")


if __name__ == "__main__":
    main()
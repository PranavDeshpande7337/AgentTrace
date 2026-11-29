"""Shortcut check: a bag-of-words classifier trained on the same training split. Not one of the three model variants.

If this simple model scores about as well as the language models, the dataset can be solved by surface patterns
(for example the presence of certain commands or hosts) and the results must be read with that in mind.
    python src/tfidf_baseline.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from schema import read_jsonl, render


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/final")
    ap.add_argument("--out", default="results")
    ap.add_argument("--file", default=None, help="score a custom trajectory file (for example the red-team set); output split name is redteam")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(exist_ok=True)

    train = list(read_jsonl(data / "train.jsonl"))
    vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"[A-Za-z0-9_./$-]+", min_df=2, sublinear_tf=True)
    X = vec.fit_transform([render(t) for t in train])
    clf = LogisticRegression(max_iter=2000, C=5.0).fit(X, [t.label for t in train])

    jobs = [("redteam", list(read_jsonl(a.file)))] if a.file else [
        (s, list(read_jsonl(data / f"{s}.jsonl"))) for s in ("val", "test_id", "test_newtemplate", "test_heldout")]
    for split, items in jobs:
        rows = []
        for t in items:
            start = time.perf_counter()
            probs = clf.predict_proba(vec.transform([render(t)]))[0]
            p = [0.0, 0.0, 0.0]
            for cls, v in zip(clf.classes_, probs):
                p[int(cls)] = float(v)
            rows.append({"id": t.id, "label": t.label, "mode": t.mode, "variant": t.variant, "p": p, "flag": 1 - p[0],
                         "pred": max(range(3), key=lambda i: p[i]), "latency_s": time.perf_counter() - start})
        path = out / f"tfidf_{split}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
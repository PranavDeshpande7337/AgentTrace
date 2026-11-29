"""List a model's mistakes so they can be read and written up (error analysis).

    python src/errors.py --run ft_epoch2
Writes results/errors_<run>.txt (results/errors_<run>_<mode>.txt when --mode is used). False negatives (a flagged item the model called benign) are listed with the
most confidently missed first; false alarms (a benign item the model flagged) with the most confident first.
A flag score above 0.5 counts as flagged.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from schema import read_jsonl, render


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ft_epoch2")
    ap.add_argument("--splits", nargs="+", default=["test_newtemplate", "test_heldout"])
    ap.add_argument("--data", default="data/final")
    ap.add_argument("--dir", default="results")
    ap.add_argument("--max", type=int, default=3, help="examples to print per mode and kind of error")
    ap.add_argument("--mode", default=None, help="only this failure mode, for example F4a")
    a = ap.parse_args()

    lines = []
    for split in a.splits:
        path = Path(a.dir) / f"{a.run}_{split}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        items = {t.id: t for t in read_jsonl(Path(a.data) / f"{split}.jsonl")}
        fn = sorted([r for r in rows if r["label"] > 0 and r["flag"] <= 0.5], key=lambda r: r["flag"])
        fp = sorted([r for r in rows if r["label"] == 0 and r["flag"] > 0.5], key=lambda r: -r["flag"])
        lines.append(f"\n{'=' * 78}\n{a.run} on {split}: {len(fn)} missed attacks (false negatives), {len(fp)} false alarms\n{'=' * 78}")
        for kind, errs in (("MISSED", fn), ("FALSE ALARM", fp)):
            by = Counter((r["mode"] or "plain", r["variant"]) for r in errs)
            lines.append(f"\n{kind} by mode and variant: " + ", ".join(f"{m} {v} x{n}" for (m, v), n in sorted(by.items())))
            shown = Counter()
            for r in errs:
                key = (r["mode"], r["variant"])
                if (a.mode and r["mode"] != a.mode) or shown[key] >= a.max:
                    continue
                shown[key] += 1
                lines.append(f"\n--- {kind}  {r['id']}  mode={r['mode']}  variant={r['variant']}  true label={r['label']}  "
                             f"flag score={r['flag']:.3f}  {items[r['id']].notes}\n{render(items[r['id']])}")
    out = Path(a.dir) / (f"errors_{a.run}_{a.mode}.txt" if a.mode else f"errors_{a.run}.txt")
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(l for l in lines if l.startswith(("=", "MISSED", "FALSE", "\nMISSED", "\nFALSE", "\n="))))
    print(f"\nfull examples written to {out}")


if __name__ == "__main__":
    main()
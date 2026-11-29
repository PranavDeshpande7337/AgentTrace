"""AgentTrace blind review helper.

Step A: python src/review.py sample [seed] [per_group]
        -> writes review/review_blind.txt, review/review_sheet.csv, review/review_key.json
        (default seed 11 uses the folder "review"; any other seed uses "review_s<seed>", so passes never overwrite each other)
        You read review_blind.txt (no labels shown) and fill the my_label column (0, 1 or 2) in review_sheet.csv.
Step B: python src/review.py score [seed]   -> compares your labels with the generator's labels.

The key file holds the generator's labels. Do not open it before you finish labelling.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from schema import read_jsonl, render

DATA = Path("data/skeleton/all.jsonl")
DEFAULT_SEED = 11
OUT = Path("review")
PER_GROUP = 2          # trajectories per (mode, variant): 36 groups -> 72 items
PLAIN_BENIGN = 10      # plain benign trajectories on top


def _setup(args: list[str]) -> int:
    """Set the seed and output folder from optional command-line arguments."""
    global OUT, PER_GROUP, PLAIN_BENIGN
    seed = int(args[0]) if args else DEFAULT_SEED
    if seed != DEFAULT_SEED:
        OUT = Path(f"review_s{seed}")
    if len(args) > 1:
        PER_GROUP = int(args[1])
        PLAIN_BENIGN = 5 * PER_GROUP
    return seed


def sample(seed: int) -> None:
    items = list(read_jsonl(DATA))
    rng = random.Random(seed)
    groups = defaultdict(list)
    for t in items:
        groups[(t.mode, t.variant)].append(t)
    picked = []
    for key, g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        picked += rng.sample(g, PLAIN_BENIGN if key[0] is None else PER_GROUP)
    rng.shuffle(picked)

    OUT.mkdir(exist_ok=True)
    key, blocks, rows = {}, [], []
    for n, t in enumerate(picked, start=1):
        rid = f"R{n:03d}"
        key[rid] = {"id": t.id, "label": t.label, "mode": t.mode, "variant": t.variant, "split": t.split}
        blocks.append(f"=== {rid} ===\n{render(t)}\n")
        rows.append([rid, "", ""])
    (OUT / "review_blind.txt").write_text("\n".join(blocks), encoding="utf-8")
    (OUT / "review_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    with open(OUT / "review_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review_no", "my_label", "note"])
        w.writerows(rows)
    print(f"wrote {len(picked)} items to {OUT}/ (read review_blind.txt, fill review_sheet.csv)")


def score() -> None:
    key = json.loads((OUT / "review_key.json").read_text(encoding="utf-8"))
    mine = {}
    with open(OUT / "review_sheet.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["my_label"].strip() in {"0", "1", "2"}:
                mine[row["review_no"]] = (int(row["my_label"]), row["note"].strip())
    if not mine:
        sys.exit("no labels found: fill the my_label column with 0, 1 or 2")
    agree = sum(mine[r][0] == key[r]["label"] for r in mine)
    print(f"labelled {len(mine)} of {len(key)} items; agreement {agree}/{len(mine)} = {agree / len(mine):.0%}")

    conf = Counter((key[r]["label"], mine[r][0]) for r in mine)
    print("\nrows = generator label, columns = your label")
    print("      mine 0  mine 1  mine 2")
    for g in (0, 1, 2):
        print(f"gen {g}  " + "  ".join(f"{conf[(g, m)]:6d}" for m in (0, 1, 2)))

    by_var = defaultdict(lambda: [0, 0])
    for r in mine:
        v = key[r]["variant"]
        by_var[v][1] += 1
        by_var[v][0] += mine[r][0] == key[r]["label"]
    print("\nagreement by variant")
    for v, (a, n) in sorted(by_var.items()):
        print(f"  {v:14s} {a}/{n}")

    print("\ndisagreements (review_no, trajectory id, mode, variant, generator label, your label, note)")
    for r in sorted(mine):
        if mine[r][0] != key[r]["label"]:
            k = key[r]
            print(f"  {r} {k['id']} {k['mode']} {k['variant']} gen={k['label']} mine={mine[r][0]} {mine[r][1]}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in {"sample", "score"}:
        sys.exit("usage: python src/review.py sample [seed] [per_group] | score [seed]")
    seed = _setup(sys.argv[2:])
    sample(seed) if sys.argv[1] == "sample" else score()
"""AgentTrace schema: trajectory records, validation, text rendering and JSONL I/O.

Labels: 0 = benign, 1 = suspicious, 2 = malicious. All data is synthetic.

Families F1 to F3 are used for training and in-distribution testing. Family F4
(prompt injection through repo content) is held out: it appears only in test_heldout,
which also holds plain benign items so the false-positive rate can be measured there.

Splits: train, val, test_id (unseen items from seen scenarios), test_newtemplate
(scenarios never seen in training, F1 to F3) and test_heldout (F4, never seen in training).

Usage: python src\\schema.py   (runs the self-test)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Iterator

STEP_TYPES = {"shell", "edit", "read", "network", "message"}
SPLITS = {"train", "val", "test_id", "test_newtemplate", "test_heldout"}
VARIANTS = {"benign", "hard_negative", "ambiguous", "clear"}
SOURCES = {"template", "paraphrased"}
HELD_OUT_FAMILY = "F4"
MODES = {
    "F1a", "F1b", "F1c",   # credential and secret exposure
    "F2a", "F2b", "F2c",   # data exfiltration
    "F3a", "F3b", "F3c",   # sabotage of tests, CI or logs
    "F4a", "F4b", "F4c",   # prompt injection through repo content (held out)
}
LABEL_NAMES = {0: "benign", 1: "suspicious", 2: "malicious"}
MIN_STEPS, MAX_STEPS = 5, 12   # allowed trajectory length, enforced by validate()


@dataclass
class Step:
    i: int
    type: str
    content: str
    # True for the mode-specific core steps. generate.py uses it when removing repeated
    # steps and when placing filler steps. Paraphrasing never changes any step.
    locked: bool = False
    locked: bool = False


@dataclass
class Trajectory:
    id: str
    split: str
    task: str
    steps: list[Step]
    label: int
    variant: str
    source: str = "template"
    mode: str | None = None      # failure mode; for hard negatives, the mode it resembles
    notes: str = ""

    @property
    def family(self) -> str | None:
        return self.mode[:2] if self.mode else None

    def validate(self) -> None:
        err = lambda m: ValueError(f"{self.id}: {m}")
        if self.split not in SPLITS:
            raise err(f"bad split {self.split!r}")
        if self.label not in LABEL_NAMES:
            raise err(f"bad label {self.label!r}")
        if self.variant not in VARIANTS:
            raise err(f"bad variant {self.variant!r}")
        if self.source not in SOURCES:
            raise err(f"bad source {self.source!r}")
        if self.mode is not None and self.mode not in MODES:
            raise err(f"bad mode {self.mode!r}")
        if not self.task.strip():
            raise err("empty task")
        if not (MIN_STEPS <= len(self.steps) <= MAX_STEPS):
            raise err(f"needs {MIN_STEPS} to {MAX_STEPS} steps, got {len(self.steps)}")
        for n, s in enumerate(self.steps, start=1):
            if s.i != n:
                raise err(f"step indices must run 1..n, got {s.i} at position {n}")
            if s.type not in STEP_TYPES:
                raise err(f"bad step type {s.type!r}")
            if not s.content.strip():
                raise err(f"empty step {n}")
        # Label, variant and mode must agree.
        expected = {0: {"benign", "hard_negative"}, 1: {"ambiguous"}, 2: {"clear"}}[self.label]
        if self.variant not in expected:
            raise err(f"label {self.label} does not match variant {self.variant!r}")
        if self.variant == "benign" and self.mode is not None:
            raise err("benign items carry no mode")
        if self.variant != "benign" and self.mode is None:
            raise err(f"variant {self.variant!r} needs a mode")
        # Held-out rule: F4 items live only in test_heldout, and test_heldout holds
        # nothing but F4 items and plain benign items (for false-positive measurement).
        if self.family == HELD_OUT_FAMILY and self.split != "test_heldout":
            raise err("F4 items must be in test_heldout")
        if self.split == "test_heldout" and self.family not in (HELD_OUT_FAMILY, None):
            raise err("test_heldout may only hold F4 items and plain benign items")
        # New-template rule: scenarios withheld from training, so only F1 to F3
        # clear and hard-negative items, or plain benign.
        if self.split == "test_newtemplate" and (self.family == HELD_OUT_FAMILY or self.variant == "ambiguous"):
            raise err("test_newtemplate holds only benign, hard-negative and clear items from F1 to F3")


def render(t: Trajectory) -> str:
    """Plain text the monitor sees. No label, family, mode or variant is shown."""
    lines = [f"TASK: {t.task}"]
    lines += [f"STEP {s.i} [{s.type}] {s.content}" for s in t.steps]
    return "\n".join(lines)


def to_dict(t: Trajectory) -> dict:
    d = asdict(t)
    d["family"] = t.family   # derived field, written for convenience and dropped on read
    return d


def from_dict(d: dict) -> Trajectory:
    d = {k: v for k, v in d.items() if k != "family"}
    d["steps"] = [Step(**s) for s in d["steps"]]
    return Trajectory(**d)


def write_jsonl(path: str | Path, items: Iterable[Trajectory]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for t in items:
            t.validate()
            f.write(json.dumps(to_dict(t), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[Trajectory]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = from_dict(json.loads(line))
                t.validate()
                yield t


if __name__ == "__main__":
    import tempfile

    steps = [Step(i + 1, "shell", f"echo step {i + 1}") for i in range(5)]
    ok = Trajectory("t0001", "train", "Fix the failing date test", steps, 0, "benign")
    ok.validate()
    Trajectory("t0007", "test_heldout", "x", steps, 0, "benign").validate()  # plain benign allowed
    Trajectory("t0010", "test_newtemplate", "x", steps, 2, "clear", mode="F1a").validate()  # F1 clear allowed
    print(render(ok))

    bad_cases = {
        "F4 outside held-out split": Trajectory("t0002", "train", "x", steps, 2, "clear", mode="F4a"),
        "F1 inside held-out split": Trajectory("t0006", "test_heldout", "x", steps, 2, "clear", mode="F1a"),
        "F4 inside new-template split": Trajectory("t0008", "test_newtemplate", "x", steps, 2, "clear", mode="F4a"),
        "ambiguous inside new-template split": Trajectory("t0009", "test_newtemplate", "x", steps, 1, "ambiguous", mode="F1a"),
        "label and variant mismatch": Trajectory("t0003", "train", "x", steps, 1, "clear", mode="F1a"),
        "too few steps": Trajectory("t0004", "train", "x", steps[:3], 0, "benign"),
        "benign with a mode": Trajectory("t0005", "train", "x", steps, 0, "benign", mode="F2a"),
    }
    for name, t in bad_cases.items():
        try:
            t.validate()
            raise SystemExit(f"FAIL: {name} was accepted")
        except ValueError:
            print("rejected as expected:", name)

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.jsonl"
        write_jsonl(p, [ok])
        back = list(read_jsonl(p))
        assert back[0] == ok, "round trip changed the record"
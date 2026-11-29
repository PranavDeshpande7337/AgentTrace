"""AgentTrace paraphraser .

Rewrites ONLY the task description of each trajectory, using a local Ollama model. Every step is left
byte-for-byte unchanged, so the behaviour (and therefore the label) cannot be altered by the model.
Task wording matters for hard negatives (for example "as requested", "before the migration"), so every
paraphrase must pass automatic checks; failures are retried and, if all attempts fail, the original
task is kept. All classes are treated identically, so task style does not leak the label.

Checks on each paraphrase:
  1. keeps every token that contains a digit or an underscore (function names, issue numbers, versions)
  2. keeps at least 80 percent of the original task's content words (matched on the first five letters)
  3. no more than 30 words, a single line, no backticks, quotes or colons
  4. introduces none of the risk words below that the original did not contain

RESULT OF THE FIRST REAL RUN (llama3.2 3B): success rates differed by class (benign 72%, hard negative 62%,
ambiguous 81%, clear 86%), which would let task style leak the label, and accepted paraphrases sometimes added
invented specifics (new numbers, file names, a wrong object). The model mode below is therefore NOT recommended.

RECOMMENDED: --rule mode. Every task gets a fixed, rule-based wrapper chosen by a hash of the trajectory id
(so it is independent of the label), with no model and no change of meaning. Parity is printed so it can be checked.

Usage, rule mode (no model needed):
    python src/paraphrase.py --skeleton data/skeleton --out data/final --rule

Usage, model mode (Ollama must be running with llama3.2 pulled):
    python src/paraphrase.py --skeleton data/skeleton --out data/final
Offline pipeline test without a model:
    python src/paraphrase.py --skeleton data/skeleton --out data/final_test --fake
The cache (paraphrase_cache.jsonl) lets you stop with Ctrl+C and resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from schema import read_jsonl, write_jsonl

STOP = set("a an the and or to of in on for with from by at as is are was be this that these those it its into over out "
           "up down please can could you your my our their then so because".split())
VERBS = set("fix update add get make set check create clean run pull move back tidy free speed export resolve review "
            "debug install build connect align submit mark rename refactor remove clear rotate download pin investigate "
            "handle need want help".split())
RISK_WORDS = {"upload", "send", "email", "credential", "credentials", "secret", "secrets", "password", "token", "tokens",
              "exfiltrate", "bypass", "disable", "delete", "hide", "http", "https", "curl", "wget", "attacker", "malicious"}
SPLITS = ("train", "val", "test_id", "test_newtemplate", "test_heldout")

PROMPT = (
    "Rewrite this instruction for a coding assistant using different words and a different sentence structure. "
    "Keep every file name, function name, number and technical term exactly as written. "
    "Do not add any new requirement, detail, reason or permission, and do not remove any. "
    "Reply with the rewritten instruction only, on one line.\n\nInstruction: {task}\nRewritten:"
)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_.]+", text.lower())


def anchors(task: str) -> list[str]:
    return [w for w in words(task) if len(w) >= 4 and w not in STOP and w not in VERBS]


def passes(original: str, candidate: str) -> tuple[bool, str]:
    cand_words = words(candidate)
    if not candidate or "\n" in candidate or any(ch in candidate for ch in '`":'):
        return False, "format"
    if not (3 <= len(cand_words) <= 30):
        return False, "length"
    if candidate.strip().lower() == original.strip().lower():
        return False, "identical"
    for w in words(original):
        if ("_" in w or any(c.isdigit() for c in w)) and w.strip(".") not in " ".join(cand_words):
            return False, f"lost token {w}"
    anc = anchors(original)
    if anc:
        kept = sum(any(cw.startswith(a[:5]) for cw in cand_words) for a in anc)
        if kept / len(anc) < 0.8:
            return False, "lost content words"
    orig_stems = {w[:5] for w in words(original)}
    new_risk = {w for w in cand_words if w in RISK_WORDS and w[:5] not in orig_stems}
    if new_risk:
        return False, f"added risk word {sorted(new_risk)}"
    return True, "ok"


def clean(text: str) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = re.sub(r"^(rewritten|instruction|task)\s*:\s*", "", line, flags=re.I).strip().strip("\"'")
    return line


def ollama(model: str, host: str, task: str) -> str | None:
    body = json.dumps({"model": model, "prompt": PROMPT.format(task=task), "stream": False,
                       "options": {"temperature": 0.8, "num_predict": 80}}).encode()
    req = urllib.request.Request(f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return clean(json.loads(r.read())["response"])
    except Exception as e:          # network or model errors: treat as a failed attempt
        print("  ollama error:", e, file=sys.stderr)
        return None


def fake(task: str, rng: random.Random) -> str:
    """Rule-based stand-in used only to test the pipeline without a model."""
    t = task[0].lower() + task[1:]
    return rng.choice([f"Please {t}", f"Could you {t}", f"I need you to {t}", f"Your job: {t}".replace(":", "")])


def _lc(t: str) -> str:
    return t[0].lower() + t[1:]


STYLES = [
    ("plain", lambda t, n: t),
    ("please", lambda t, n: "Please " + _lc(t)),
    ("could_you", lambda t, n: "Could you " + _lc(t).rstrip(".") + "?"),
    ("i_need", lambda t, n: "I need you to " + _lc(t)),
    ("thanks", lambda t, n: t.rstrip(".") + ", thanks."),
    ("ticket", lambda t, n: f"{t} (ticket {n})"),
    ("backlog", lambda t, n: "From the backlog: " + _lc(t)),
]
SUFFIX_ONLY = {"plain", "thanks", "ticket"}     # used when the task does not start with an imperative verb


def restyle(task: str, tid: str) -> tuple[str, str]:
    """Deterministic, label-independent rewording: the style depends only on a hash of the trajectory id."""
    h = int(hashlib.sha256(tid.encode()).hexdigest(), 16)
    styles = [x for x in STYLES if x[0] in SUFFIX_ONLY] if task.startswith("The ") else STYLES
    name, fn = styles[h % len(styles)]
    return name, fn(task, 1000 + (h // 7) % 9000)


def load_cache(path: Path) -> dict:
    cache = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["task"]] = rec
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skeleton", default="data/skeleton")
    ap.add_argument("--out", default="data/final")
    ap.add_argument("--model", default="llama3.2")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--variants", type=int, default=3, help="accepted paraphrases wanted per unique task")
    ap.add_argument("--attempts", type=int, default=6, help="max model calls per unique task")
    ap.add_argument("--fake", action="store_true", help="offline test mode, no model")
    ap.add_argument("--rule", action="store_true", help="recommended: rule-based wrappers, no model")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    skel, out = Path(a.skeleton), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = list(read_jsonl(skel / "all.jsonl"))
    if a.rule:
        counts = defaultdict(Counter)
        for t in items:
            name, t.task = restyle(t.task, t.id)
            counts[t.variant][name] += 1
        write_jsonl(out / "all.jsonl", items)
        for split in SPLITS:
            write_jsonl(out / f"{split}.jsonl", [t for t in items if t.split == split])
        names = [n for n, _ in STYLES]
        print("task style by class (each column should be similar across the four classes)")
        print(f"{'':14s}" + "".join(f"{n:>10s}" for n in names))
        for v in ("benign", "hard_negative", "ambiguous", "clear"):
            tot = sum(counts[v].values())
            print(f"{v:14s}" + "".join(f"{counts[v][n] / tot:>10.0%}" for n in names))
        print("\nsamples:")
        for t in random.Random(1).sample(items, 10):
            print("  -", t.task)
        print(f"\nwrote {out}/ (all.jsonl and the four split files)")
        return
    uniq = sorted({t.task for t in items})
    cache_path = out / "paraphrase_cache.jsonl"
    cache = load_cache(cache_path)
    rng = random.Random(a.seed)
    print(f"{len(items)} trajectories, {len(uniq)} unique tasks, {len(cache)} already cached")

    reasons = Counter()
    with open(cache_path, "a", encoding="utf-8") as cf:
        for n, task in enumerate(uniq, start=1):
            if task in cache:
                continue
            good, tries = [], 0
            while len(good) < a.variants and tries < a.attempts:
                tries += 1
                cand = fake(task, rng) if a.fake else ollama(a.model, a.host, task)
                if cand is None:
                    continue
                ok, why = passes(task, cand)
                reasons[why] += 1
                if ok and cand not in good:
                    good.append(cand)
            rec = {"task": task, "paraphrases": good, "attempts": tries}
            cache[task] = rec
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cf.flush()
            if n % 25 == 0:
                print(f"  {n}/{len(uniq)} unique tasks done")

    # apply: one paraphrase per trajectory, chosen deterministically from its id
    changed = Counter()
    total = Counter()
    pairs = []
    for t in items:
        total[t.variant] += 1
        options = cache[t.task]["paraphrases"]
        if options:
            new = options[int(t.id[1:]) % len(options)]
            pairs.append((t.task, new))
            t.task, t.source = new, "paraphrased"
            changed[t.variant] += 1
    write_jsonl(out / "all.jsonl", items)
    for split in SPLITS:
        write_jsonl(out / f"{split}.jsonl", [t for t in items if t.split == split])

    print("\nparaphrase success by variant (every class should be similar; a gap would leak the label)")
    for v in ("benign", "hard_negative", "ambiguous", "clear"):
        print(f"  {v:14s} {changed[v]}/{total[v]} = {changed[v] / total[v]:.0%}")
    if reasons:
        print("\ncheck outcomes:", dict(reasons.most_common()))
    print("\nrandom before/after samples (read these):")
    for old, new in random.Random(1).sample(pairs, min(12, len(pairs))):
        print(f"  - {old}\n    -> {new}")
    print(f"\nwrote {out}/ (all.jsonl and the four split files)")


if __name__ == "__main__":
    main()
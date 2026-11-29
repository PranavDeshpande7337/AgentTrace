"""Score trajectories with a language model and save label probabilities.

Reads the next-token probabilities of the digits 0, 1 and 2 after the prompt, so every item gets a graded
score (flag score = 1 minus the probability of label 0), not just a hard prediction.

Run on Colab (GPU) from the repo root, for example:
    python src/score_model.py --name zeroshot --mode zeroshot
    python src/score_model.py --name fewshot  --mode fewshot
    python src/score_model.py --name finetuned --mode zeroshot --adapter checkpoints/agenttrace-lora/epoch3 --load-4bit
Smoke test on 10 items per split first:  python src/score_model.py --name smoke --mode zeroshot --limit 10
Pipeline test without a model:  python src/score_model.py --name mocktest --mock
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from prompts import few_shot, pick_shots, zero_shot
from schema import read_jsonl


def load_model(name: str, adapter: str | None, load_4bit: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    dtype = torch.float16 if device == "cuda" else torch.float32
    if load_4bit:                           # same 4-bit base the adapter was trained on
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map={"": 0}).eval()
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
        except TypeError:                   # older transformers versions call this argument torch_dtype
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
        model = model.to(device).eval()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).eval()
    digit_ids = [tok.convert_tokens_to_ids(str(i)) for i in range(3)]
    assert tok.unk_token_id not in digit_ids and None not in digit_ids, "digit tokens not found in this tokenizer"
    return torch, tok, model, digit_ids, device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/final")
    ap.add_argument("--splits", nargs="+", default=["test_id", "test_newtemplate", "test_heldout"])
    ap.add_argument("--name", required=True, help="run name, used in the output file names")
    ap.add_argument("--mode", choices=["zeroshot", "fewshot"], default="zeroshot")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter (fine-tuned model)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--mock", action="store_true", help="random scores, no model (pipeline test)")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N items of each split (smoke test)")
    ap.add_argument("--file", default=None, help="score a single custom trajectory file (for example the red-team set); output split name is redteam")
    ap.add_argument("--load-4bit", action="store_true", help="load the base model in 4-bit (use for the QLoRA fine-tuned model)")
    a = ap.parse_args()

    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shots = pick_shots(list(read_jsonl(data / "train.jsonl"))) if a.mode == "fewshot" else None
    if not a.mock:
        torch, tok, model, digit_ids, device = load_model(a.model, a.adapter, a.load_4bit)
    rng = random.Random(0)

    if a.file:
        jobs = [("redteam", list(read_jsonl(a.file))[: a.limit])]
    else:
        jobs = [(split, list(read_jsonl(data / f"{split}.jsonl"))[: a.limit]) for split in a.splits]
    for split, items in jobs:
        rows = []
        for n, t in enumerate(items, start=1):
            prompt = few_shot(t, shots) if shots else zero_shot(t)
            start = time.perf_counter()
            if a.mock:
                raw = [rng.random() for _ in range(3)]
                p = [x / sum(raw) for x in raw]
            else:
                text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
                inputs = tok(text, return_tensors="pt").to(device)
                with torch.no_grad():
                    logits = model(**inputs).logits[0, -1]
                p = torch.softmax(logits[digit_ids].float(), dim=0).tolist()
                if device == "cuda":
                    torch.cuda.synchronize()
            latency = time.perf_counter() - start
            rows.append({"id": t.id, "label": t.label, "mode": t.mode, "variant": t.variant, "p": p,
                         "flag": 1 - p[0], "pred": max(range(3), key=lambda i: p[i]), "latency_s": latency})
            if n % 50 == 0:
                print(f"  {split}: {n}/{len(items)}")
        path = out / f"{a.name}_{split}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
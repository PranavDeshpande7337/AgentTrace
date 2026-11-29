"""QLoRA fine-tuning of the AgentTrace monitor (run on Colab, T4 GPU).

The model is trained on exactly the quantity it is scored on: the next-token logits for the digits 0, 1 and 2
after the zero-shot prompt, with a cross-entropy loss over those three logits. Batch size is 1 with gradient
accumulation, so no padding is involved. The adapter is saved after every epoch and the validation AUROC
(benign versus flagged) is logged, so the epoch can be chosen on validation data, not on a test set.

    python src/train_lora.py --out checkpoints/agenttrace-lora
    python src/train_lora.py --out checkpoints/seed8 --seed 8        (optional second seed)
Smoke test:  python src/train_lora.py --out checkpoints/smoke --limit 16 --epochs 1
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from prompts import zero_shot
from schema import read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="data/final")
    ap.add_argument("--out", default="checkpoints/agenttrace-lora")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=16, help="examples per optimiser step")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N training and validation items (smoke test)")
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_linear_schedule_with_warmup

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))

    tok = AutoTokenizer.from_pretrained(a.model)
    digit_ids = [tok.convert_tokens_to_ids(str(i)) for i in range(3)]
    assert tok.unk_token_id not in digit_ids and None not in digit_ids, "digit tokens not found"

    def encode(items):
        enc = []
        for t in items:
            text = tok.apply_chat_template([{"role": "user", "content": zero_shot(t)}], tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt", truncation=True, max_length=1536).input_ids
            enc.append((ids, t.label))
        return enc

    train = encode(list(read_jsonl(Path(a.data) / "train.jsonl"))[: a.limit])
    val = encode(list(read_jsonl(Path(a.data) / "val.jsonl"))[: a.limit])
    print(f"train {len(train)}, val {len(val)}, longest prompt {max(x[0].shape[1] for x in train + val)} tokens")

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, device_map={"": 0})
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total_updates = a.epochs * (len(train) // a.accum + 1)
    sched = get_linear_schedule_with_warmup(opt, max(1, total_updates // 20), total_updates)
    scaler = torch.amp.GradScaler("cuda")
    dev = "cuda"

    def digit_logits(ids):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(input_ids=ids.to(dev)).logits[0, -1]
        return logits[digit_ids].float()

    def evaluate():
        model.eval()
        losses, probs, labels = [], [], []
        with torch.no_grad():
            for ids, y in val:
                lg = digit_logits(ids)
                losses.append(F.cross_entropy(lg[None], torch.tensor([y], device=dev)).item())
                probs.append(torch.softmax(lg, 0).tolist()); labels.append(y)
        model.train()
        flag = np.array([1 - p[0] for p in probs]); y_flag = np.array([int(y > 0) for y in labels])
        auc = roc_auc_score(y_flag, flag) if 0 < y_flag.sum() < len(y_flag) else float("nan")
        return float(np.mean(losses)), float(auc)

    model.train()
    log = out / "train_log.jsonl"
    step = 0
    for epoch in range(1, a.epochs + 1):
        order = list(range(len(train))); random.shuffle(order)
        running, start = [], time.time()
        for n, i in enumerate(order, start=1):
            ids, y = train[i]
            loss = F.cross_entropy(digit_logits(ids)[None], torch.tensor([y], device=dev))
            scaler.scale(loss / a.accum).backward()
            running.append(loss.item())
            if n % a.accum == 0 or n == len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
        val_loss, val_auc = evaluate()
        model.save_pretrained(out / f"epoch{epoch}")
        rec = {"epoch": epoch, "train_loss": float(np.mean(running)), "val_loss": val_loss, "val_auroc": val_auc,
               "minutes": round((time.time() - start) / 60, 1)}
        print(rec)
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
    print(f"done. Choose the epoch with the best val_auroc (earlier epoch on a tie) and score it with --adapter {out}/epochN --load-4bit")


if __name__ == "__main__":
    main()
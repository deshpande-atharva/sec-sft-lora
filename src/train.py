#!/usr/bin/env python3
"""LoRA SFT of Qwen2.5-0.5B-Instruct on SEC drug-extraction data.

CPU-only run: base model frozen in fp32, LoRA adapters trained with
HF Trainer, gradient checkpointing, small batches. Loss is computed on
assistant tokens only (see src/data.py).

Usage:
    python -m src.train --smoke            # 16 examples, 4 steps, timing only
    python -m src.train                    # full run (2 epochs)
    python -m src.train --epochs 1 --output-dir runs/v1
"""
import argparse
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from src.data import Collator, SFTDataset, token_length_stats

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_LEN = 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=1,
                    help="micro-batch size; keep 1 on this 6GB VM because the "
                         "151k-vocab logits for long sequences dominate memory")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--output-dir", default=str(ROOT / "runs" / "lora-v1"))
    ap.add_argument("--smoke", action="store_true",
                    help="train on 16 examples for a few steps to measure step time")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16",
                    help="base-model dtype; bf16 halves weight memory on this 6GB VM")
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="disable gradient checkpointing (faster, more memory)")
    ap.add_argument("--resume-from-checkpoint", default=None,
                    help="path to a Trainer checkpoint dir to resume from "
                         "(the VM restarts occasionally; checkpoints are "
                         "saved every 5 steps)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    stats = token_length_stats(ROOT / "data" / "train.jsonl", tokenizer, args.max_len)
    print("token lengths (train):", json.dumps(stats))
    if stats["over_max_len"]:
        print(f"WARNING: {stats['over_max_len']} examples exceed max_len and will be truncated")

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.config.use_cache = False
    # NOTE: do NOT use peft.prepare_model_for_kbit_training here: it upcasts
    # the whole bf16 base model to fp32 (2GB weights + a transient 3GB peak
    # on this 6GB VM) and was the cause of the OOM kills. Plain bf16 + LoRA
    # with gradient checkpointing is what fits.
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    # Required with gradient checkpointing: without it the checkpointed
    # segments have no grad_fn and backward fails with
    # "element 0 of tensors does not require grad".
    if not args.no_grad_ckpt:
        model.enable_input_require_grads()
    # Keep LoRA weights in fp32 for stable Adam updates while the frozen
    # base stays bf16 (halves weight memory vs the prepare_model path).
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.data = param.data.to(torch.float32)
    model.print_trainable_parameters()

    ds = SFTDataset(ROOT / "data" / "train.jsonl", tokenizer, max_len=args.max_len)
    if args.smoke:
        from torch.utils.data import Subset
        ds = Subset(ds, list(range(16)))
        args.epochs = 1.0
        max_steps = 4
    else:
        max_steps = -1

    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        save_strategy="steps",
        save_steps=5,
        save_total_limit=10,
        report_to=[],
        seed=args.seed,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        gradient_checkpointing=not args.no_grad_ckpt,
        gradient_checkpointing_kwargs=None if args.no_grad_ckpt else {"use_reentrant": False},
        group_by_length=True,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=Collator(tokenizer.pad_token_id),
    )
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    dt = time.time() - t0
    print(f"training took {dt:.1f}s for {result.global_step} steps "
          f"({dt / max(result.global_step, 1):.1f}s/step)")
    print("final train loss:", result.training_loss)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    with open(out / "train_summary.json", "w") as f:
        json.dump({
            "base_model": args.model,
            "dtype": args.dtype,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "max_len": args.max_len,
            "global_step": result.global_step,
            "train_loss": result.training_loss,
            "seconds": dt,
            "seconds_per_step": dt / max(result.global_step, 1),
            "token_length_stats": stats,
            "smoke": args.smoke,
        }, f, indent=2)
    print("saved adapter to", out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Merge a LoRA adapter into the base model and save the full model.

Usage: python -m src.merge --adapter runs/lora-v1 --out runs/merged-v1
The merged model is used for GGUF conversion + Ollama serving.
"""
import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="runs/lora-v1")
    ap.add_argument("--out", default="runs/merged-v1")
    ap.add_argument("--model", default=BASE_MODEL)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    adapter = root / args.adapter if not Path(args.adapter).is_absolute() else Path(args.adapter)
    out = root / args.out if not Path(args.out).is_absolute() else Path(args.out)

    print("loading base + adapter...")
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, str(adapter))
    merged = model.merge_and_unload()
    merged.save_pretrained(out)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.save_pretrained(out)
    print("merged model saved to", out)


if __name__ == "__main__":
    main()

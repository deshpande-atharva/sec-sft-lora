"""Dataset prep for SEC drug-extraction SFT.

Renders each example as Qwen2.5 ChatML and tokenizes it with the loss
masked to the assistant completion only (prompt tokens -> -100).
"""
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent


def render_messages(example):
    return [
        {"role": "system", "content": example["system"]},
        {"role": "user", "content": example["instruction"] + "\n\nExcerpt:\n" + example["input"]},
        {"role": "assistant", "content": example["output"]},
    ]


class SFTDataset(Dataset):
    def __init__(self, path, tokenizer, max_len=1024):
        self.rows = [json.loads(l) for l in open(path)]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        ex = self.rows[idx]
        messages = render_messages(ex)
        prompt = self.tokenizer.apply_chat_template(
            messages[:2], tokenize=False, add_generation_prompt=True
        )
        completion = ex["output"] + "<|im_end|>"
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        completion_ids = self.tokenizer(completion, add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + completion_ids)[: self.max_len]
        labels = ([-100] * len(prompt_ids) + completion_ids)[: self.max_len]
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": [1] * len(input_ids),
        }


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, features):
        maxlen = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attn = [], [], []
        for f in features:
            pad = maxlen - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attn.append(f["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


def token_length_stats(path, tokenizer, max_len=1024):
    """Report token lengths without training (used for the smoke test)."""
    rows = [json.loads(l) for l in open(path)]
    lens = []
    for ex in rows:
        messages = render_messages(ex)
        prompt = tokenizer.apply_chat_template(
            messages[:2], tokenize=False, add_generation_prompt=True
        )
        n = len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) + len(
            tokenizer(ex["output"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        )
        lens.append(n)
    over = sum(1 for n in lens if n > max_len)
    return {"n": len(lens), "max": max(lens), "mean": sum(lens) / len(lens),
            "over_max_len": over}

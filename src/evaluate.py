#!/usr/bin/env python3
"""Before/after evaluation: base Qwen2.5-0.5B-Instruct vs LoRA fine-tune.

Generates on the held-out test set (all four templates) with greedy
decoding, parses the JSON, and reports:
  - JSON parse rate
  - program-name precision / recall / F1 (extract_all)
  - drug-name set F1 (list_names)
  - field-level token F1 + exact-match rate, averaged over matched programs
    (single_drug, mechanism, extract_all)
Metrics are computed identically for base and fine-tuned models from the
same prompts. Run:  python -m src.evaluate --adapter runs/lora-v1
"""
import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import render_messages

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _as_str(x):
    """Stringify a value for scoring. Model output is free-form JSON, so a
    list field may contain dicts (e.g. clinical_trials as objects) or a
    string field may hold a list; flatten instead of crashing."""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        return " ".join(_as_str(v) for v in x.values())
    if isinstance(x, list):
        return " ".join(_as_str(v) for v in x)
    return str(x)


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", _as_str(s).lower()).strip()


def tokens(s):
    return norm(s).split()


def token_f1(pred, gold):
    pt, gt = set(tokens(pred)), set(tokens(gold))
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    inter = len(pt & gt)
    prec = inter / len(pt)
    rec = inter / len(gt)
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def list_f1(pred_list, gold_list):
    """Best-match token F1 averaged over gold items (recall-oriented)."""
    if not gold_list and not pred_list:
        return 1.0
    if not gold_list or not pred_list:
        return 0.0
    scores = []
    for g in gold_list:
        scores.append(max(token_f1(p, g) for p in pred_list))
    return sum(scores) / len(scores)


def extract_json(text):
    """Pull the first {...} JSON object out of model output, if any."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def match_programs(pred_programs, gold_programs):
    """Match by normalized name; return list of (pred, gold) pairs + unmatched."""
    gold_by_name = {norm(g["name"]): g for g in gold_programs}
    pairs, unmatched_pred, unmatched_gold = [], [], list(gold_programs)
    for p in pred_programs:
        key = norm(p.get("name", ""))
        if key in gold_by_name:
            pairs.append((p, gold_by_name.pop(key)))
            unmatched_gold = [g for g in unmatched_gold if norm(g["name"]) != key]
        else:
            unmatched_pred.append(p)
    return pairs, unmatched_pred, unmatched_gold


STRING_FIELDS = ["mechanism_of_action", "target", "indication", "status"]
LIST_FIELDS = ["aliases", "clinical_trials", "upcoming_milestones"]


def score_program_pair(pred, gold):
    scores = {}
    for f in STRING_FIELDS:
        g = gold.get(f, "")
        if not g:
            continue
        scores[f] = token_f1(pred.get(f, ""), g)
        scores[f + "__em"] = 1.0 if norm(pred.get(f, "")) == norm(g) else 0.0
    for f in LIST_FIELDS:
        g = gold.get(f, []) or []
        if not g:
            continue
        scores[f] = list_f1(pred.get(f, []) or [], g)
    return scores


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, max_new_tokens=384, batch_size=4):
    tokenizer.padding_side = "left"
    outputs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False)
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        for j, ids in enumerate(out):
            gen = ids[enc["input_ids"].shape[1]:]
            text = tokenizer.decode(gen, skip_special_tokens=True)
            outputs.append(text)
        print(f"  generated {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return outputs


def evaluate(model, tokenizer, rows, tag, raw=None):
    golds = [json.loads(ex["output"]) for ex in rows]
    if raw is None:
        prompts = []
        for ex in rows:
            messages = render_messages(ex)
            prompt = tokenizer.apply_chat_template(
                messages[:2], tokenize=False, add_generation_prompt=True
            )
            prompts.append(prompt)
        t0 = time.time()
        raw = generate_batch(model, tokenizer, prompts)
        secs = time.time() - t0
        # Persist raw generations BEFORE scoring: if scoring ever crashes (or
        # the VM restarts), the ~30 min of generation is not lost.
        with open(ROOT / "docs" / f"eval-raw-{tag}.json", "w") as f:
            json.dump([{"chunk_id": ex["chunk_id"], "template": ex["template"],
                        "raw": r} for ex, r in zip(rows, raw)], f, indent=2)
    else:
        secs = 0.0
    parsed = [extract_json(r) for r in raw]

    agg = defaultdict(list)
    parse_ok = 0
    details = []
    for ex, gold, pred, text in zip(rows, golds, parsed, raw):
        rec = {"chunk_id": ex["chunk_id"], "template": ex["template"], "raw": text[:2000]}
        if pred is None:
            rec["parsed"] = False
            details.append(rec)
            continue
        parse_ok += 1
        rec["parsed"] = True
        rec["pred"] = pred
        tpl = ex["template"]
        if tpl == "extract_all":
            pp = pred.get("programs", []) if isinstance(pred, dict) else []
            gp = gold.get("programs", [])
            pairs, un_pred, un_gold = match_programs(pp, gp)
            prec = len(pairs) / len(pp) if pp else (1.0 if not gp else 0.0)
            rec_all = len(pairs) / len(gp) if gp else (1.0 if not pp else 0.0)
            agg["prog_precision"].append(prec)
            agg["prog_recall"].append(rec_all)
            if prec + rec_all:
                agg["prog_f1"].append(2 * prec * rec_all / (prec + rec_all))
            for p, g in pairs:
                for k, v in score_program_pair(p, g).items():
                    agg[k].append(v)
        elif tpl == "list_names":
            pg = set(norm(d) for d in (pred.get("drugs", []) or []))
            gg = set(norm(d) for d in gold.get("drugs", []))
            inter = len(pg & gg)
            prec = inter / len(pg) if pg else (1.0 if not gg else 0.0)
            recall = inter / len(gg) if gg else (1.0 if not pg else 0.0)
            agg["name_precision"].append(prec)
            agg["name_recall"].append(recall)
            if prec + recall:
                agg["name_f1"].append(2 * prec * recall / (prec + recall))
        elif tpl == "single_drug":
            for k, v in score_program_pair(pred, gold).items():
                agg[k].append(v)
        elif tpl == "mechanism":
            for f in ("mechanism_of_action", "target"):
                g = gold.get(f, "")
                if g:
                    agg[f].append(token_f1(pred.get(f, ""), g))
        details.append(rec)

    summary = {"model": tag, "n": len(rows), "parse_rate": parse_ok / len(rows),
               "gen_seconds": round(secs, 1)}
    for k, v in sorted(agg.items()):
        summary[k] = round(sum(v) / len(v), 4) if v else None
        summary[k + "__n"] = len(v)
    return summary, details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(ROOT / "runs" / "lora-v1"))
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--only", choices=["base", "tuned"], default=None)
    ap.add_argument("--out", default=str(ROOT / "docs" / "eval-results.json"))
    ap.add_argument("--from-raw", action="store_true",
                    help="re-score saved docs/eval-raw-<tag>.json without "
                         "regenerating (no model load)")
    args = ap.parse_args()

    torch.set_num_threads(4)
    rows = [json.loads(l) for l in open(ROOT / "data" / "test.jsonl")]

    if args.from_raw:
        # Rescore only: no tokenizer/model needed.
        results = {}
        for tag in ("base", "tuned"):
            if args.only and args.only != tag:
                continue
            p = ROOT / "docs" / f"eval-raw-{tag}.json"
            saved = json.load(open(p))
            assert [(s["chunk_id"], s["template"]) for s in saved] == \
                   [(ex["chunk_id"], ex["template"]) for ex in rows], \
                   f"{p} does not align with data/test.jsonl"
            s, d = evaluate(None, None, rows, tag, raw=[x["raw"] for x in saved])
            results[tag] = s
            results[tag + "_details"] = d
            print(json.dumps(s, indent=2))
            with open(ROOT / "docs" / f"eval-results-{tag}.json", "w") as f:
                json.dump({tag: s, tag + "_details": d}, f, indent=2)
        for tag in ("base", "tuned"):
            if tag not in results:
                p = ROOT / "docs" / f"eval-results-{tag}.json"
                if p.exists():
                    with open(p) as f:
                        results.update(json.load(f))
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        print("wrote", out)
        return

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results = {}
    if args.only != "tuned":
        print("loading base model...")
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
        base.eval()
        s, d = evaluate(base, tokenizer, rows, "base")
        results["base"] = s
        results["base_details"] = d
        print(json.dumps(s, indent=2))
        # Save immediately: the VM restarts occasionally and a kill here
        # must not lose the finished half of the eval.
        with open(ROOT / "docs" / "eval-results-base.json", "w") as f:
            json.dump({"base": s, "base_details": d}, f, indent=2)
        del base
    if args.only != "base":
        print("loading fine-tuned model (base + LoRA)...")
        m = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
        m = PeftModel.from_pretrained(m, args.adapter)
        m.eval()
        s, d = evaluate(m, tokenizer, rows, "tuned")
        results["tuned"] = s
        results["tuned_details"] = d
        print(json.dumps(s, indent=2))
        with open(ROOT / "docs" / "eval-results-tuned.json", "w") as f:
            json.dump({"tuned": s, "tuned_details": d}, f, indent=2)

    # Merge in any per-model file saved by an earlier (possibly interrupted)
    # run, so a resumed half-run still produces a complete combined file.
    for tag in ("base", "tuned"):
        if tag not in results:
            p = ROOT / "docs" / f"eval-results-{tag}.json"
            if p.exists():
                with open(p) as f:
                    results.update(json.load(f))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()

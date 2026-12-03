# Eval report — base vs fine-tuned (held-out test set)

**Model:** Qwen2.5-0.5B-Instruct, LoRA r=16/alpha=32, 2 epochs, lr 1e-4,
effective batch 8, max length 1024, loss on assistant tokens only.
**Test set:** 15 chunks / 58 examples (chunk-disjoint from train).
**Decoding:** greedy (temperature 0), max 384 new tokens, batch size 4.
**Metrics:** JSON parse rate; program-name precision/recall/F1
(`extract_all`); drug-name set F1 (`list_names`); field-level token F1
and exact-match rate on matched programs (`single_drug`, `mechanism`,
`extract_all`). Field scores skip gold fields that are empty in the
excerpt (e.g. a drug whose mechanism is not stated).

## Results

Source: `docs/eval-results.json` (raw generations in
`docs/eval-raw-base.json` / `docs/eval-raw-tuned.json`, so the scores can
be recomputed without re-running generation:
`python -m src.evaluate --from-raw`). 58 held-out examples, greedy
decoding, max 384 new tokens. Base generation took 1496.1 s, tuned
1960.3 s (the tuned model emits longer, more complete JSON).

| Metric | Base | Tuned | n (base / tuned) |
|---|---|---|---|
| JSON parse rate | 1.000 (58/58) | 0.966 (56/58) | 58 / 58 |
| Program precision, `extract_all` | 0.267 | 0.857 | 15 / 14 |
| Program recall, `extract_all` | 0.267 | 0.857 | 15 / 14 |
| Drug-name precision, `list_names` | 0.733 | 0.933 | 15 / 15 |
| Drug-name recall, `list_names` | 0.800 | 0.933 | 15 / 15 |
| Drug-name set F1, `list_names` | 0.944 | 1.000 | 12 / 14 |
| Mechanism token-F1 | 0.225 | 0.618 | 32 / 39 |
| Target token-F1 | 0.420 | 0.657 | 32 / 39 |
| Indication token-F1 | 0.438 | 0.620 | 18 / 25 |
| Status token-F1 | 0.696 | 0.784 | 18 / 25 |
| Clinical-trials token-F1 | 0.192 | 0.459 | 15 / 21 |
| Aliases token-F1 | 0.074 | 0.537 | 9 / 12 |
| Upcoming-milestones token-F1 | 0.111 | **0.000** | 6 / 8 |
| Mean field token-F1 (7 fields above) | 0.308 | 0.525 | 130 / 169 |
| Status exact-match | 0.556 | 0.680 | 18 / 25 |
| Mechanism exact-match | 0.000 | 0.080 | 18 / 25 |
| Indication exact-match | 0.111 | 0.280 | 18 / 25 |
| Target exact-match | 0.111 | 0.240 | 18 / 25 |

Reading the numbers:

- **The headline win is program identification.** On `extract_all`
  (return every program in the excerpt as structured JSON), the base
  model finds about a quarter of the programs (P/R 0.267); the tuned
  model finds 0.857 on both. Drug-name listing improves the same way
  (P 0.733 → 0.933, R 0.800 → 0.933).
- **Field content improves across the board** — mechanism 0.225 →
  0.618, target 0.420 → 0.657, aliases 0.074 → 0.537, clinical trials
  0.192 → 0.459. Exact-match stays low (mechanism EM 0.08): the tuned
  model paraphrases correctly more often than it reproduces the label
  verbatim, which is expected for free-text fields.
- **Two regressions, reported as measured.** JSON parse rate drops
  1.000 → 0.966 (2 of 58 tuned outputs unparseable — see below), and
  upcoming-milestones token-F1 drops 0.111 → 0.000: the tuned model
  emits `"upcoming_milestones": []` on the scored pairs even where the
  gold lists milestones. (Milestones are sparse in the labels, and the
  tuned model learned the frequent empty-list pattern.)
- **The `n` column matters.** Field scores are only computed where the
  gold field is non-empty *and* (for `extract_all`) the program was
  matched by name, so tuned `n` is larger — it matched more programs.
  The mean field token-F1 (0.308 → 0.525) is therefore not a
  like-for-like average over identical pairs; it is reported alongside
  the per-field `n` for that reason.
- **Program F1 is not headlined on purpose.** The harness only averages
  F1 over examples where both precision and recall are non-zero, so the
  raw `prog_f1` reads 1.000 for both models (base n=4, tuned n=12) —
  a conditional average that would overstate the base model. Precision
  and recall (n=15/14) are the honest headline numbers.

### The two unparseable tuned outputs

1. `alny-elebsiran`, `single_drug`: the JSON is well-formed except for
   a missing `]` closing the `clinical_trials` array (3 `[` vs 2 `]`);
   generation hit the token limit mid-list.
2. `ionis-dawnzera`, `extract_all`: degenerate repetition — the model
   repeats `"OLE cohort switched to DAWNZERA;"` until the 384-token
   limit and never closes the JSON object.

Both are real failure modes of the 0.5B model, not harness artifacts:
the same prompts parse fine for the base model.

## Training run

Source: `runs/lora-v1/train_summary.json` (adapter not committed) and
`runs/train-full.log`. Full 2-epoch run: 46 optimizer steps in 6231.9 s
(≈1h 44m, 135.5 s/step), final mean train loss **0.3360**. Loss
trajectory (logged every ~5 steps): 0.6663 (epoch 0.22) → 0.5359 (0.45)
→ 0.3438 (0.67) → 0.2611 (0.90) → 0.3391 (1.09, epoch-2 reshuffle) →
0.2300 (1.31) → 0.2026 (1.54) → 0.2112 (1.76) → 0.2652 (1.99).

This run is a *relaunch*: an identical first run reached step 35/46
before a VM restart killed it with nothing saved (the run had
`save_strategy="no"`). The relaunched run used 5-step checkpoints
(`save_steps=5`, checkpoints 5–46 kept) plus a `--resume-from-checkpoint`
flag, so a restart can no longer wipe the whole run. The eval run was
also interrupted once by a restart and once by a scoring crash; both
are fixed in `src/evaluate.py` (per-model results and raw generations
are saved immediately, `python -m src.evaluate --from-raw` re-scores
saved generations, and scoring flattens dict-valued list items instead
of crashing).

## Limitations (read before citing these numbers)

- Small data: 236 examples from 4 RNA-therapeutics companies. The model
  learns the extraction format/task, not general biomedical knowledge.
- Split is by excerpt, not by drug. Two drugs straddle the split via
  different excerpts, and the test facts (trials, milestones) are unseen
  in both cases:
  - olezarsen: TRYNGOLZA (approved, FCS) in train; olezarsen for sHTG
    (CORE/CORE2/ESSENCE, PDUFA date) in test. Shared: the apoC-III
    mechanism/target only.
  - WVE-N531: the `wve-003-n531-10q` chunk (train) contains a one-line
    mechanism summary, while `wve-n531-mech` / `wve-n531-data`
    (FORWARD-53 results, NDA plan) are in test.
  Every other test drug appears only in test. Treat the numbers as
  "extraction from unseen excerpts", not "unseen drugs".
- Field token-F1 is a soft overlap metric on short strings; it rewards
  paraphrase overlap, not factual correctness. The program-name F1 and
  status exact-match are the hardest numbers here.
- Base-model numbers come from the same prompts with no task formatting
  help; the base model was never taught the JSON schema, so part of the
  gap is format learning, not knowledge.

## Ollama live-generation check

**Not verified.** The merged model exists (`runs/merged-v1`, 1.9 GB),
but the GGUF conversion could not be run: `scripts/llama-cpp/`
contains only the upstream converter entry point, which imports
llama.cpp's `conversion/` support package — that package is not
vendored in this repo, and fetching it from the llama.cpp repository
was blocked by an execution-risk check on the checkout, so the
conversion step needs an explicit go-ahead before it is attempted.
Until then there is no `sec-sft-lora` GGUF file and no Ollama
live-generation transcript; `docs/ollama.md` records the exact
commands to run once the conversion is unblocked. Nothing in this
report claims an Ollama result.

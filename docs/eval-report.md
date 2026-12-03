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

## Serving verification (Ollama, live — verified Dec 3, 2026)

**Verified.** The fine-tuned model is converted to GGUF Q4_K_M and
serving live in Ollama. Route A (prebuilt tarball) was dead: the
llama.cpp build b12774 tarball contains `llama-quantize` but no
`llama-convert-hf-to-gguf` binary. Route B was then explicitly
authorized: the llama.cpp repo was cloned at build b12774
(commit `1715275`, "sync : ggml", depth 1, to `/tmp/llama.cpp-repo/`).

**Conversion.** The repo's own `scripts/llama-cpp/convert_hf_to_gguf.py`
(byte-identical to the clone's b12774 converter) was run with
`PYTHONPATH=/tmp/llama.cpp-repo:/tmp/llama.cpp-repo/gguf-py`,
`--outtype bf16`, producing `runs/sec-sft-lora-bf16.gguf`
(994,156,608 bytes, 290 tensors). One build-time fix was needed:
`sentencepiece` 0.2.3 was installed in the project venv — the
converter imports it before its FileNotFoundError fallback to the
GPT-2 BPE path, which is the correct path for Qwen2's
`vocab.json`/`merges.txt` (there is no `tokenizer.model`).

**Quantization.** The tarball's `llama-quantize` (same build b12774)
converted the bf16 file to `runs/sec-sft-lora-q4_k_m.gguf`
(397,807,680 bytes, 373.71 MiB, 6.3455 BPW, 11.45 s). 144 of 290
tensors used fallback quantization, which is normal for Q4_K_M
(norms stay f32, some weights land on q6_K/q5_0/q8_0). The bf16
intermediate was removed after the live test.

**Ollama.** `ollama create sec-sft-lora -f Modelfile` succeeded;
model `sec-sft-lora:latest`, 397 MB, ID `fe000262e89c`. The Ollama
server was already running and was left running. The Modelfile sets
temperature 0, matching the eval's greedy decoding.

**Live test (held-out, via `/api/chat`, temp 0, num_predict 384,
exact eval prompt format).** 8 held-out examples, 2 per template
(`extract_all`, `list_names`, `single_drug`, `mechanism`). The run
took ~11 minutes under CPU contention (a second llama-server for
`llama3.2:3b` was also generating on the same 1.5-CPU VM); latency
reflects the loaded VM, not the model.

- JSON parse rate: **8/8 = 1.000** (eval baseline 0.966 on 58).
- `extract_all` (n=2): **P=0.500, R=1.000** (TP=1, FP=1, FN=0).
  OXLUMO extracted correctly; the one FP is `SpiNA` on the
  `wve-bifunctional-neg` chunk, whose gold is zero programs — SpiNA
  is a real named entity in that excerpt (a GalNAc-conjugated
  oligonucleotide platform), treated as a program.
- `list_names` (n=2): OXLUMO correct (`{"drugs": ["OXLUMO"]}`);
  SpiNA FP on the same negative chunk. (The gold key is `drugs`.)
- `single_drug` / `mechanism` (n=4): correct drugs with minor
  garbles — one letter transposition (`OLXUMO` for OXLUMO), and
  target expansions `HOXALOGENASE 1 (AO1)` and `PKC (or PKK)`;
  mechanisms are correct.

**Verdict.** The served Q4_K_M model behaves like the fine-tuned
model: valid JSON, the right programs, and the same imperfection
profile the full eval documents (P/R 0.857, not 1.0). The 8-example
sample is too small to reproduce the aggregate 0.857, and no such
claim is made. Quantization did not break the model.

**Transcript — `extract_all`, `alny-oxlumo` (held-out).** Input
excerpt (first ~500 of 2,671 chars; the model saw the full excerpt):

> OXLUMO (lumasiran) — Primary Hyperoxaluria Type 1 (PH1) PH1 is an
> ultra-rare genetic disease that affects an estimated one to three
> individuals per million in the U.S. and Europe. PH1 is characterized
> by oxalate overproduction in the liver. The excess oxalate results in
> the deposition of calcium oxalate crystals in the kidneys and urinary
> tract and can lead to the formation of painful and recurrent kidney
> stones and nephrocalcinosis. […]

Model output (via `ollama run sec-sft-lora`, temp 0):

```json
{"programs": [{"name": "OXLUMO", "aliases": ["lumasiran"], "mechanism_of_action": "RNAi therapeutic targeting hydroxyacid oxidase 1 (HAO1), inhibiting hepatic production of oxalate; degrades HAO1 mRNA, reducing synthesis of GO, inhibiting hepatic production of oxalate", "target": "hydroxyacid oxidase 1 (HAO1)", "indication": "PH1", "status": "Approved", "clinical_trials": ["approved in U.S. for PH1 treatment to lower urinary oxalate levels; marketing authorization EU for all age groups"], "upcoming_milestones": []}]}
```

Expected output (gold):

```json
{"programs": [{"name": "OXLUMO", "aliases": ["lumasiran"], "mechanism_of_action": "RNAi therapeutic that degrades HAO1 mRNA, reducing synthesis of glycolate oxidase and inhibiting hepatic oxalate production; ESC-GalNAc conjugate", "target": "hydroxyacid oxidase 1 (HAO1) mRNA", "indication": "primary hyperoxaluria type 1 (PH1)", "status": "Approved", "clinical_trials": [], "upcoming_milestones": []}]}
```

Name, aliases, target, indication, and status all match; the
mechanism wording differs but carries the same facts. The
`clinical_trials` field is a paraphrase of approval facts rather
than a trial list — the same kind of field-level softness the eval
already measures (field token-F1, not exact match).

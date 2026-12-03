# sec-sft-lora

Supervised fine-tuning (SFT) + LoRA of a small open model
(**Qwen2.5-0.5B-Instruct**) for **drug-pipeline extraction from SEC filings**:
given an excerpt from a 10-K / 10-Q, extract the drug development programs
it describes as structured JSON (drug name, aliases, mechanism of action,
target, indication, development status, clinical trials, upcoming
milestones). Same domain as the author's
[clinic-bot-extraction](https://github.com/deshpande-atharva/clinic-bot-extraction)
and [sec-rag](https://github.com/deshpande-atharva/sec-rag) projects.

## Results (held-out test set, 15 chunks / 58 examples)

See [docs/eval-report.md](docs/eval-report.md) for the full report.
Headline numbers (greedy decoding, base vs fine-tuned, same prompts):

| Metric | Base Qwen2.5-0.5B-Instruct | Fine-tuned (LoRA) |
|---|---|---|
| JSON parse rate | 1.000 (58/58) | 0.966 (56/58) |
| Program precision / recall (`extract_all`) | 0.267 / 0.267 | **0.857 / 0.857** |
| Drug-name precision / recall (`list_names`) | 0.733 / 0.800 | **0.933 / 0.933** |
| Mean field token-F1 (7 fields, matched programs) | 0.308 | **0.525** |
| Status exact-match | 0.556 | 0.680 |

Two honest regressions: upcoming-milestones token-F1 0.111 → 0.000
(the tuned model emits empty milestone lists), and parse rate 1.000 →
0.966 (2 unparseable outputs). Full table, failure modes, and caveats
in `docs/eval-report.md`.

## Data

- **60 verbatim chunks** (~100k chars) from public SEC EDGAR 10-K / 10-Q
  filings for Alnylam (ALNY), Wave Life Sciences (WVE), Ionis (IONS) and
  Arrowhead (ARWR). Sources and line ranges: `data/SOURCES.md`,
  `scripts/extract_chunks.py`.
- **Hand-labeled** by reading each excerpt — no LLM-generated labels, no
  synthetic text. Schema follows clinic-bot-extraction. Labels are in
  `data/labels.json`; the method and rules are in `docs/labeling.md`.
- **236 examples** (178 train / 58 test) from 4 prompt templates per
  chunk/program: `extract_all`, `single_drug`, `list_names`, `mechanism`.
  Split is by chunk, so no excerpt appears in both train and test.
  58 drug programs labeled in total; 3 chunks are deliberate negatives
  (no named drug program → `{"programs": []}`).

## Training

- Base model: `Qwen/Qwen2.5-0.5B-Instruct` (bf16 weights, frozen).
- LoRA: r=16, alpha=32, dropout 0.05, all attention + MLP projections
  (8.8M trainable params, 1.75%).
- HF Trainer, loss on assistant tokens only, 2 epochs, lr 1e-4 (cosine),
  effective batch 8 (micro-batch 1 × grad-accum 8), max length 1024,
  gradient checkpointing. CPU-only run on a 6GB VM.
- LoRA adapter: `runs/lora-v1` (not committed — see `.gitignore`).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m src.train --epochs 2 --output-dir runs/lora-v1
```

## Evaluation

```bash
python -m src.evaluate --adapter runs/lora-v1   # base vs tuned, test set
```

Generates on the held-out set with greedy decoding and reports JSON parse
rate, program-name precision/recall/F1, drug-name set F1, and field-level
token F1 / exact match. Full numbers: `docs/eval-report.md`.

## Serving the fine-tuned model with Ollama

**Status: not yet verified.** The merged model (`runs/merged-v1`) is
built, but the GGUF conversion is pending: the converter entry point in
`scripts/llama-cpp/` needs llama.cpp's `conversion/` support package,
which is not vendored here, and fetching it was blocked by an
execution-risk check — it needs an explicit go-ahead before it is
attempted. Once unblocked, the steps are:

```bash
python -m src.merge --adapter runs/lora-v1 --out runs/merged-v1
# convert to GGUF with llama.cpp, then:
ollama create sec-sft-lora -f Modelfile
ollama run sec-sft-lora
```

See `docs/ollama.md` for the exact commands used.

## Repo layout

```
src/
  build_dataset.py   hand labels + chunks -> train.jsonl / test.jsonl
  data.py            ChatML rendering + completion-only tokenization
  train.py           LoRA SFT (HF Trainer + PEFT)
  evaluate.py        base-vs-tuned eval harness (greedy, field-level F1)
  merge.py           merge LoRA adapter into the base model
scripts/
  strip_filing.py    EDGAR filing HTML -> clean text (BeautifulSoup)
  extract_chunks.py  verbatim chunk extraction from EDGAR filing text
  llama-cpp/
    convert_hf_to_gguf.py  GGUF converter entry point (llama.cpp,
                           MIT-licensed). NOTE: it imports llama.cpp's
                           `conversion/` support package, which is NOT
                           vendored here — the script cannot run
                           standalone as committed. See docs/ollama.md.
data/
  chunks.jsonl       60 excerpts with per-chunk provenance
  labels.json        hand labels (58 programs)
  train.jsonl / test.jsonl
  SOURCES.md         filing sources + labeling summary
docs/
  eval-report.md     before/after numbers + limitations
  labeling.md        labeling rules
  ollama.md          GGUF + Ollama serving notes
tests/
  test_data.py       chunk/label/split validation
  test_eval.py       eval-harness unit tests on fixtures
```

## Honesty notes / limitations

- Every technology named here is imported and used by the code:
  PyTorch, Hugging Face Transformers, PEFT/LoRA, Accelerate (via HF
  Trainer), BeautifulSoup (filing HTML stripping). Ollama + GGUF
  serving is described but **not yet verified** — the conversion step
  is pending (see above); no Ollama result is claimed. No TensorFlow,
  CUDA, MLflow, Kubeflow, LangChain, or TRL anywhere in this repo —
  training uses HF Trainer + PEFT directly.
- The dataset is small (236 examples, 4 companies, RNA-therapeutics
  domain). The model learns the extraction *format and task*, not general
  biomedical knowledge; expect it to struggle on companies, modalities,
  or filing styles outside this distribution.
- Eval numbers are from a single real run on the held-out set — reported
  as measured, good or bad. The test split is by excerpt, not by drug:
  a few drugs appear in both splits via different excerpts (see
  `docs/eval-report.md`).
- CPU training on this VM is slow (~2h for 2 epochs); see `docs/eval-report.md`
  for the measured step time and the scale decisions that followed.

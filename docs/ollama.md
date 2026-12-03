# Serving the fine-tuned model with Ollama

## Status: conversion pending (not verified)

The merged model (`runs/merged-v1`) is built, but **no GGUF file and
no Ollama model exist yet**. The converter entry point in
`scripts/llama-cpp/convert_hf_to_gguf.py` imports llama.cpp's
`conversion/` support package, which is not vendored in this repo, so
the script cannot run as committed. Fetching that package from the
llama.cpp repository was blocked by an execution-risk check on the
checkout; do not attempt the fetch again without an explicit go-ahead
from the user. Once unblocked, run the steps below and record the live
transcript in `docs/eval-report.md`.

## Environment note

This VM has no Docker daemon and `/usr/local/bin` is ephemeral: a VM
restart during this build wiped the pre-installed Ollama binary, so
Ollama 0.40.19 was reinstalled from the official GitHub release
(`ollama-linux-amd64.tar.zst`, extracted with the `zstandard` Python
package because `zstd`/`apt` were unavailable). If `ollama` is missing
again after a restart, repeat that reinstall before the steps below.

## Steps (run after training + merge)

```bash
# 1. Merge the LoRA adapter into the base model
python -m src.merge --adapter runs/lora-v1 --out runs/merged-v1

# 2. Convert the merged HF model to GGUF (Q4_K_M)
python scripts/llama-cpp/convert_hf_to_gguf.py runs/merged-v1 \
    --outfile runs/sec-sft-lora-q4_k_m.gguf --outtype q4_k_m

# 3. Create the Ollama model (Modelfile in repo root)
ollama create sec-sft-lora -f Modelfile

# 4. Start the server (if not running) and test a live generation
ollama serve &
ollama run sec-sft-lora "Extract the drug programs from this excerpt: ..."
```

## Modelfile

```
FROM ./runs/sec-sft-lora-q4_k_m.gguf
PARAMETER temperature 0
PARAMETER num_predict 512
SYSTEM "You are a biomedical information extraction assistant. Extract drug development programs from SEC filing excerpts. Return only valid JSON."
```

Temperature 0 matches the greedy decoding used in `src/evaluate.py`,
so the Ollama output is directly comparable to the eval numbers.

## Verified live generation

_Paste the verified `ollama run` transcript in docs/eval-report.md after
running it; do not claim a live generation that was not run._

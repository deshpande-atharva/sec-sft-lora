# Serving the fine-tuned model with Ollama

## Status: verified Dec 3, 2026

The merged model (`runs/merged-v1`) is converted to GGUF Q4_K_M and
serving live in Ollama as `sec-sft-lora:latest`. Route A (prebuilt
tarball) was dead — the llama.cpp build b12774 tarball ships
`llama-quantize` but no `llama-convert-hf-to-gguf` binary. Route B
was explicitly authorized: the llama.cpp repo was cloned at b12774
(commit `1715275`) and the repo's own converter was run with the
cloned `conversion/` package on its path. Full verification, live
transcript, and per-example results: `docs/eval-report.md`,
"Serving verification". One build-time note: the converter imports
`sentencepiece` before its fallback to the GPT-2 BPE path, so
`sentencepiece` 0.2.3 is installed in the project venv.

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

# 2. Convert the merged HF model to GGUF (Q4_K_M).
# The converter's --outtype has no q4_k_m: convert to bf16 first,
# then quantize with the llama-quantize binary from the same
# llama.cpp build (b12774). The converter needs the cloned
# conversion/ package on PYTHONPATH (it is not vendored here).
git clone --depth 1 --branch b12774 \
    https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp-repo/
PYTHONPATH=/tmp/llama.cpp-repo:/tmp/llama.cpp-repo/gguf-py \
    .venv/bin/python scripts/llama-cpp/convert_hf_to_gguf.py \
    runs/merged-v1 --outfile runs/sec-sft-lora-bf16.gguf --outtype bf16
/tmp/llama.cpp-b12774/llama-b12774/llama-quantize \
    runs/sec-sft-lora-bf16.gguf runs/sec-sft-lora-q4_k_m.gguf Q4_K_M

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

Verified Dec 3, 2026. Transcript and per-example results are in
`docs/eval-report.md`, "Serving verification": 8 held-out examples,
JSON parse 8/8, `extract_all` P=0.500 / R=1.000 on the 2-example
sample (one SpiNA false positive on a negative chunk), OXLUMO
extracted correctly on the transcript example.

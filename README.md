# llm-finetune

A playground for fine-tuning LLMs on domain knowledge. Each effort pairs a base
model with a hand-built training corpus distilled from real documentation and
source code, then trains locally with [Unsloth](https://unsloth.ai) and exports
adapters, merged models, or GGUF for inference.

## First test: Gemma 4 E2B × SciJava / ImageJ / Fiji

Fine-tune **Gemma 4 E2B** (QLoRA, 4-bit) so it develops deep knowledge of
**SciJava Ops** and the **ImageJ / Fiji ecosystem** — the ops framework,
imglib2 containers, plugin architecture, the macro language, scripting, update
sites, debugging, and distribution packaging.

E2B is the first local run because the 8 GB laptop GPU cannot hold E4B
(measured: the embedding-table floor alone exceeds VRAM). The training
script is model-agnostic — `--model` points at any local Gemma 4 dir or Hub
repo, so an **E4B (or larger) run** can follow later from cloud or a bigger
local GPU without code changes. Adapter output dirs are derived from the
model name, so runs never collide.

- **Corpus:** ten source repos (scijava, imagej, imglib2, scijava-common,
  imagej-ops, flimj-ops, fiji, scripting, imagej.github.io) shallow-cloned into
  `sources/` (gitignored), plus the ImageJ wiki in `imagej.github.io`.
- **Data:** ChatML QA rows (`{"messages": [{"role": "user", ...}, {"role":
  "assistant", ...}]}`) generated from the sources, covering six content buckets
  — ops framework mechanics, op walkthroughs, task→op mapping, Fiji ecosystem,
  troubleshooting, and scripting recipes.
- **Training:** Unsloth + TRL on an RTX 3070 (8 GB), `max_seq_length = 1024`,
  assistant-turn masking; Colab/Kaggle fallback if local OOMs.

The full procedure lives in
[`gemma4-e4b-scijava-finetune-guide.md`](gemma4-e4b-scijava-finetune-guide.md).

## Repository layout

```
gemma4-e4b-scijava-finetune-guide.md   the step-by-step finetune guide
assemble.py                            stage parts → jsonl, shuffle, 95/5 split
train_gemma4.py                        QLoRA training (--model / --smoke / --resume)
test_lora.py                           qualitative adapter test (--prompt / --base)
tests/
  smoke-test-instructions.md           step-by-step smoke-test runbook
data/
  parts/                               QA batches, the source of truth
  scijava_ops.jsonl                    assembled: ops + task-mapping + scripting
  fiji_ecosystem.jsonl                 assembled: ecosystem + troubleshooting
  wiki_qa.jsonl                        assembled: wiki-derived QA
  train.jsonl / eval.jsonl             shuffled 95/5 split (seed 3407)
  EXPANSION.md                         handoff notes for growing the dataset
sources/                               cloned corpus repos (gitignored)
outputs/                               checkpoints, adapter, merged/GGUF (gitignored)
.venv/                                 uv-managed environment (gitignored)
```

## Quick start

```bash
uv venv .venv && .venv/bin/pip install unsloth   # see guide §1
.venv/bin/python assemble.py                     # rebuild data/*.jsonl + split
.venv/bin/python train_gemma4.py --smoke         # 60-step pipeline check
.venv/bin/python train_gemma4.py                 # full 3-epoch run (E2B default)
.venv/bin/python train_gemma4.py --model <dir|repo>   # any other Gemma 4 model
.venv/bin/python test_lora.py                    # qualitative test of the adapter
.venv/bin/python test_lora.py --base             # same probes, un-adapted baseline
```

Before training: stop any process holding VRAM (`llama-server` etc. — the
3070/2000-Ada has only 8 GB). The E2B checkpoint is already local
(`~/workspaces/llm/safetensor/gemma_4/base/E2B`), so no download is needed;
an HF token (`HF_TOKEN` env or `hf auth login`) is only required for the Hub
fallback or a future gated download such as `unsloth/gemma-4-E4B-it`.

Regenerate or extend the data by editing files in `data/parts/` and re-running
`assemble.py` — see `data/EXPANSION.md` for the pass-2 plan.

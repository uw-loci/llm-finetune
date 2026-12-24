# llm-finetune

A playground for fine-tuning LLMs on domain knowledge. Each effort pairs a base
model with a hand-built training corpus distilled from real documentation and
source code, then trains locally with [Unsloth](https://unsloth.ai) and exports
adapters, merged models, or GGUF for inference.

## First test: Gemma 4 E4B × SciJava / ImageJ / Fiji

Fine-tune **Gemma 4 E4B** (QLoRA, 4-bit) so it develops deep knowledge of
**SciJava Ops** and the **ImageJ / Fiji ecosystem** — the ops framework,
imglib2 containers, plugin architecture, the macro language, scripting, update
sites, debugging, and distribution packaging.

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
train_gemma4_e4b.py                    QLoRA training (--smoke / --resume)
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
.venv/bin/python train_gemma4_e4b.py --smoke     # 60-step pipeline check
.venv/bin/python train_gemma4_e4b.py             # full 2-epoch run
```

Before training: stop any process holding VRAM (`llama-server` etc. — the
3070/2000-Ada has only 8 GB) and make an HF token available (`HF_TOKEN` env
or `hf auth login`) for the gated `unsloth/gemma-4-E4B-it` download.

Regenerate or extend the data by editing files in `data/parts/` and re-running
`assemble.py` — see `data/EXPANSION.md` for the pass-2 plan.

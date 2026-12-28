"""Qualitative test of a trained SciJava LoRA adapter.

Loads the adapter (Unsloth, 4-bit — same stack as train_gemma4.py) and
asks built-in probe questions covering the dataset's buckets, or any
--prompt you supply. Run twice — once with --base, once without — to
see what the fine-tune actually changed. The loss curves say the run
was healthy; only the answers say whether the dataset was enough.

Usage:
    .venv/bin/python test_lora.py                     # built-in probes + adapter
    .venv/bin/python test_lora.py --base              # same probes, un-adapted base
    .venv/bin/python test_lora.py --prompt "..." [--prompt "..."]
    .venv/bin/python test_lora.py --adapter outputs/e2b-scijava-lora

Machine notes: mirror train_gemma4.py — stop anything holding VRAM
(basalt/llama-server) first; offload_layers="auto" is the safety net.
Decoding is greedy, so base-vs-adapter comparison is deterministic.
"""

# Must precede torch/unsloth/huggingface_hub imports: ~/.bashrc sets
# HF_HUB_OFFLINE=1 globally (mirrors train_gemma4.py).
import os

os.environ["HF_HUB_OFFLINE"] = "0"

import argparse

import torch
from unsloth import FastModel

# Probe questions covering the dataset buckets (README): ops mechanics,
# op walkthroughs, task->op mapping, Fiji ecosystem, troubleshooting,
# scripting, plus update-site packaging. The last one is a canary — its
# answer is in the training data (row 0), so it should come back
# nearly verbatim; the rest probe generalization.
PROBES = [
    ("ops mechanics",
     "How do I run an op by name with SciJava Ops? Show the OpEnvironment "
     "entry point and how inputs and hints are passed."),
    ("op walkthrough",
     "Walk through what the filter.gauss op does: the Gaussian kernel, how "
     "sigma maps to the kernel, and how boundary pixels are handled."),
    ("task -> op mapping",
     "I need to segment nuclei in a 2D fluorescence image in Fiji. Which "
     "ops or plugins would you reach for, and why?"),
    ("ecosystem",
     "What is the relationship between imglib2, scifio, and ImageJ2? Where "
     "does RandomAccessibleInterval fit in?"),
    ("troubleshooting",
     "An op application fails with a type-adaptation error. How would you "
     "diagnose and fix it?"),
    ("scripting",
     "How do I invoke a SciJava op from a Jython or BeanShell script in Fiji?"),
    ("update sites",
     "How does a Fiji update site work, and what does its site.xml look like?"),
    ("canary (in training data)",
     "What are the limitations of ImageJ 1.x plugins?"),
]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model",
                    default="/home/edward/workspaces/llm/safetensor/gemma_4/base/E2B",
                    help="base model dir (--base baseline; the default adapter "
                         "dir is derived from it, same as train_gemma4.py)")
parser.add_argument("--adapter", default=None,
                    help="adapter dir (default: "
                         "outputs/<model-dir-name>-scijava-lora)")
parser.add_argument("--base", action="store_true",
                    help="test the un-adapted base model instead")
parser.add_argument("--prompt", action="append", default=None,
                    help="custom question (repeatable); default: built-in probes")
parser.add_argument("--max-new-tokens", type=int, default=300,
                    help="generation cap per answer")
args = parser.parse_args()

adapter_dir = args.adapter or (
    f"outputs/{os.path.basename(args.model.rstrip('/')).lower()}-scijava-lora"
)
if args.base:
    load_from, mode = args.model, "base model (no adapter)"
else:
    load_from, mode = adapter_dir, f"adapter {adapter_dir} on base {args.model}"

# ---------------------------------------------------------------- load
# Passing the adapter dir works because adapter_config.json records
# base_model_name_or_path (a local dir) — Unsloth loads base + adapter.
model, tokenizer = FastModel.from_pretrained(
    model_name=load_from,
    dtype=None,               # auto-detect (bf16 on Ada)
    max_seq_length=1024,      # same budget as training
    load_in_4bit=True,
    offload_layers="auto",    # same safety net as training
    full_finetuning=False,
    token=os.environ.get("HF_TOKEN"),
)
free_gb, total_gb = (b / 1e9 for b in torch.cuda.mem_get_info())
print(f"mode: {mode}")
print(f"VRAM: {free_gb:.1f} GB free of {total_gb:.1f} GB")

# ---------------------------------------------------------------- chat template (mirror training)
from unsloth.chat_templates import get_chat_template

tokenizer = get_chat_template(
    tokenizer,
    chat_template="gemma-4",   # NON-thinking, same as training
)

# Gemma 4 is multimodal → Unsloth hands back a Processor; token-level
# bookkeeping uses the wrapped tokenizer (mirrors train_gemma4.py).
raw = getattr(tokenizer, "tokenizer", tokenizer)


def ask(prompt: str) -> str:
    # Render exactly like training: template output with the leading
    # <bos> stripped (the processor's encode does not re-add it).
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    ).removeprefix("<bos>")
    ids = torch.tensor([raw.encode(text)]).to(model.device)
    with torch.no_grad():
        out = model.generate(
            ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,               # greedy: deterministic comparison
            pad_token_id=raw.pad_token_id,
        )
    answer = raw.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    return answer.replace("<|turn>model\n", "").replace("<turn|>", "").strip()


questions = [(None, p) for p in args.prompt] if args.prompt else PROBES
for label, prompt in questions:
    header = f"[{label}] " if label else ""
    print(f"\n=== {header}{prompt}")
    print(ask(prompt), flush=True)
print("\ndone.")
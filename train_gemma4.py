"""Fine-tune a Gemma 4 model (QLoRA) on the SciJava / ImageJ / Fiji dataset.

Model-agnostic: the default --model is the local Gemma 4 E2B safetensors
dir (the 8 GB laptop GPU cannot hold E4B — see memory/guide notes);
pass --model for E4B or larger models later. The adapter is saved to
outputs/<model-dir-name>-scijava-lora, derived from the model path, so
runs for different models do not overwrite each other.

Adapted from Unsloth's Gemma 4 SFT recipe for an 8 GB laptop GPU
(RTX 2000 Ada), text-only, non-thinking chat template. See
gemma4-e4b-scijava-finetune-guide.md §4–§5.

Usage:
    .venv/bin/python train_gemma4.py --smoke   # 60 steps, lr 2e-4
    .venv/bin/python train_gemma4.py           # full run, 2 epochs, lr 1e-4
    .venv/bin/python train_gemma4.py --resume  # resume from last checkpoint
    .venv/bin/python train_gemma4.py --model /path/to/other/gemma4/model

Machine-specific notes:
    * The E2B checkpoint is pre-downloaded (HF safetensors) at
      ~/workspaces/llm/safetensor/gemma_4/base/E2B — the --model default.
    * ~/.bashrc exports HF_HUB_OFFLINE=1 — cleared below before
      huggingface_hub is imported (matters for the Hub-repo fallback).
    * A local llama-server holding ~7 GB VRAM must be stopped first;
      the script warns (does not abort) if VRAM is too tight.
    * offload_layers="auto" is kept as a safety net: the bf16 checkpoint
      (9.6 GB for E2B, 16 GB for E4B) exceeds free VRAM, so layers the
      GPU cannot hold stream from host RAM during training. Free desktop
      apps first — it may need roughly 20 GiB of system RAM headroom on
      the 30 GiB laptop.
"""

# Must precede torch/unsloth/huggingface_hub imports: ~/.bashrc sets
# HF_HUB_OFFLINE=1 globally, and the hub reads it at import time.
import os

os.environ["HF_HUB_OFFLINE"] = "0"

import argparse

import torch
from unsloth import FastModel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--smoke", action="store_true",
                    help="smoke test: max_steps=60, lr=2e-4")
parser.add_argument("--resume", action="store_true",
                    help="resume from the latest checkpoint in outputs/")
parser.add_argument("--model",
                    default="/home/edward/workspaces/llm/safetensor/gemma_4/base/E2B",
                    help="local HF-format model dir, or a Hub repo id "
                         "(e.g. unsloth/gemma-4-E4B-it for a later run)")
args = parser.parse_args()

# ---------------------------------------------------------------- load model
model, tokenizer = FastModel.from_pretrained(
    model_name=args.model,
    dtype=None,               # auto-detect (bf16 on Ada)
    max_seq_length=1024,      # 8 GB budget; try 2048 if headroom allows
    load_in_4bit=True,        # QLoRA
    # Safety net: a bf16 checkpoint larger than free VRAM (9.6 GB for
    # E2B) would otherwise have the load-time device map spill bf16
    # layers to CPU, which bnb refuses to quantize. Stream the layers
    # that do not fit from host RAM instead (slower steps; needs free
    # system RAM). "auto" is a no-op when everything fits on the GPU.
    offload_layers="auto",
    full_finetuning=False,
    token=os.environ.get("HF_TOKEN"),
)

# Warn early if something else is squatting on VRAM (e.g. llama-server).
free_gb, total_gb = (b / 1e9 for b in torch.cuda.mem_get_info())
print(f"VRAM: {free_gb:.1f} GB free of {total_gb:.1f} GB")
if free_gb < 7.0:
    print("WARNING: <7 GB free — expect OOM; stop other GPU processes "
          "(`nvidia-smi` to identify) and retry.")

# ---------------------------------------------------------------- LoRA adapters
model = FastModel.get_peft_model(
    model,
    finetune_vision_layers=False,   # text-only fine-tune
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=16,                           # 8 if OOM (guide §8)
    lora_alpha=16,                  # keep alpha == r
    lora_dropout=0,
    bias="none",
    random_state=3407,
)

# ---------------------------------------------------------------- chat template
from unsloth.chat_templates import get_chat_template

tokenizer = get_chat_template(
    tokenizer,
    chat_template="gemma-4",   # NON-thinking: recommended for E2B/E4B
)

# Gemma 4 is multimodal, so Unsloth hands back a Processor, which lacks
# the plain-tokenizer API (encode / pad_token_id). Token-level bookkeeping
# below uses the wrapped tokenizer; the trainer keeps the processor.
raw = getattr(tokenizer, "tokenizer", tokenizer)

# ---------------------------------------------------------------- dataset
from datasets import load_dataset

dataset = load_dataset(
    "json",
    data_files={"train": "data/train.jsonl", "eval": "data/eval.jsonl"},
)


def formatting_prompts_func(examples):
    convos = examples["messages"]
    texts = [
        tokenizer.apply_chat_template(
            convo, tokenize=False, add_generation_prompt=False
        ).removeprefix("<bos>")   # processor re-adds exactly one <bos>
        for convo in convos
    ]
    return {"text": texts}


dataset = dataset.map(formatting_prompts_func, batched=True)

# Rendered-length sanity check: rows exceeding max_seq_length are silently
# truncated, so eyeball the distribution before trusting a run.
lengths = sorted(len(raw.encode(t)) for t in dataset["train"]["text"])
n = len(lengths)
print(f"rendered tokens: min={lengths[0]} med={lengths[n // 2]} "
      f"p95={lengths[int(0.95 * n)]} max={lengths[-1]}")
if lengths[-1] > 1024:
    over = sum(1 for x in lengths if x > 1024)
    print(f"WARNING: {over} row(s) exceed max_seq_length=1024 — trim them.")

print("--- rendered row 0 ---")
print(dataset["train"][0]["text"][:600])

# ---------------------------------------------------------------- trainer
from trl import SFTTrainer, SFTConfig

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    eval_dataset=dataset["eval"],
    args=SFTConfig(
        dataset_text_field="text",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,      # effective batch 8
        warmup_steps=10,
        **({"max_steps": 60, "learning_rate": 2e-4} if args.smoke
           else {"num_train_epochs": 2, "learning_rate": 1e-4}),
        eval_strategy="steps",
        eval_steps=100,
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.001,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir="outputs",
        report_to="none",
    ),
)

# ---------------------------------------------------------------- mask user turns
# Train only on assistant answers (loss on user prompts ignored).
from unsloth.chat_templates import train_on_responses_only

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|turn>user\n",
    response_part="<|turn>model\n",
)

# Verify masking: -100 tokens should be the user turns.
labels = trainer.train_dataset[0]["labels"]
decoded = raw.decode(
    [raw.pad_token_id if x == -100 else x for x in labels]
)
n_masked = sum(1 for x in labels if x == -100)
print(f"--- masking check: {n_masked}/{len(labels)} tokens masked ---")
print(decoded[:600])

# ---------------------------------------------------------------- train
trainer_stats = trainer.train(resume_from_checkpoint=True if args.resume else False)
print(trainer_stats)

# ---------------------------------------------------------------- save adapter
# Derived from the model dir name so E2B / E4B / later runs never collide.
out = f"outputs/{os.path.basename(args.model.rstrip('/')).lower()}-scijava-lora"
model.save_pretrained(out)
tokenizer.save_pretrained(out)
print(f"adapter saved to {out} (merge + GGUF export: guide §7)")
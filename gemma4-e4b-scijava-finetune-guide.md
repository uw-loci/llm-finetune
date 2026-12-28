# Fine-tuning Gemma 4 E4B for SciJava Ops & the ImageJ/Fiji Ecosystem

A step-by-step guide to building a training dataset and fine-tuning **Gemma 4 E4B** with **Unsloth** so the model develops deep knowledge of **SciJava Ops** (`scijava-common`, `imagej-ops`) and the **ImageJ / Fiji ecosystem** (plugins, scripting, macro language, update sites, ImageJ2/Fiji architecture).

> **Status note (2026-12-27):** E4B QLoRA is structurally infeasible on the
> 8 GB laptop GPU (the embedding-table floor alone exceeds VRAM — see §0).
> The first local run therefore uses **Gemma 4 E2B**, downloaded at
> `~/workspaces/llm/safetensor/gemma_4/base/E2B`. The training script has
> been renamed to `train_gemma4.py` and is model-agnostic: `--model` selects
> the checkpoint (local dir or Hub repo), and the adapter is saved to
> `outputs/<model-name>-scijava-lora`. The E4B procedure below remains the
> target for a later run (cloud or a larger local GPU).

Sources reviewed (retrieved 2026-12-22):

- [Fine-tuning LLMs Guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide)
- [Datasets Guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/datasets-guide)
- [Fine-tuning Gemma 4](https://unsloth.ai/docs/models/gemma-4/train)

Your machine: RTX 3070 (8 GB VRAM), Linux, Python 3.14, `uv` installed.

---

## 0. Reality check: your hardware vs. Gemma 4 E4B

Unsloth's VRAM table for Gemma 4:

| Task | VRAM |
|---|---|
| Gemma 4 E2B training | 8 GB |
| **Gemma 4 E4B training** | **10 GB** |
| Gemma 4 E4B LoRA | 17 GB |
| Gemma 4 E2B LoRA | 8–10 GB |

You have **8 GB**. Two viable paths:

- **Path A — train locally (recommended to start).** QLoRA (4-bit) on the E4B with `max_seq_length = 1024`, `per_device_train_batch_size = 1`, gradient accumulation, and Unsloth's gradient checkpointing. Tight but feasible for a small-to-medium dataset (≤ ~2k rows, short examples). Keep individual QA examples compact so they fit in 1024 tokens.
- **Path B — train on Colab/Kaggle when local OOMs.** Kaggle's free GPU (T4 16 GB / P100) or Colab (T4, or L4/A100 on paid) run E4B QLoRA comfortably at `max_seq_length = 2048+`. Build and validate your dataset locally, then copy the JSONL and script over. The training script is identical either way.

> Unsloth's own advice: **start with QLoRA**, prefer `unsloth/gemma-4-E4B-it` QLoRA over E2B LoRA (the E4B is the better model and the 4-bit accuracy loss is minuscule). Only consider 16-bit LoRA if VRAM allows — and note **MoE (26B-A4B) is the variant where QLoRA is discouraged**; dense E4B QLoRA is fine.

---

## 1. Prerequisites & installation

### Local (this machine)

Everything lives inside this repository directory (which is a git repo). The
venv goes in `.venv/` here, the cloned source repos in `sources/`, datasets
in `data/`, and training outputs in `outputs/`.

```bash
# uv-managed environment, inside this directory
# (Python 3.14 may be too new for some CUDA wheels;
#  if wheel resolution fails, create with 3.12: uv venv .venv --python 3.12)
uv venv .venv
source .venv/bin/activate
uv pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install trl datasets accelerate bitsandbytes
```

Verify CUDA visibility:

```bash
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_memory_allocated if 0 else '')"
nvidia-smi
```

Get a Hugging Face token ([settings/tokens](https://huggingface.co/settings/tokens)) — needed to download the model (and to push later).

### Alternative: no-code

Unsloth Studio provides a web UI (`curl -fsSL https://unsloth.ai/install.sh | sh`, then `unsloth studio`), and free Colab/Kaggle notebooks exist for Gemma 4 (text/vision/audio, E4B included). The code path below gives you full control and is what the rest of this guide assumes.

---

## 2. Choose model & method

| Decision | Choice | Why |
|---|---|---|
| Model | `unsloth/gemma-4-E4B-it` | Instruct model, chat-template fine-tuning, less data than base |
| Method | **QLoRA** (`load_in_4bit = True`) | Fits 8 GB; dynamic 4-bit recovers most accuracy |
| Layers | Language + attention + MLP, **vision off** | Pure text domain (add vision later only if you want screenshot/QA-of-image training) |
| Chat template | `gemma-4` (**non-thinking**) | Unsloth recommends non-thinking for the small E2B/E4B models; thinking is for 26B/31B |
| Epochs | 1–3 (`num_train_epochs`), start with a `max_steps` smoke test | Avoid overfitting |
| Save format | LoRA adapter → merge → GGUF export | Adapter ~100 MB; GGUF for Ollama/llama.cpp on your 3070 |

Unsloth naming: `unsloth/gemma-4-E4B-it` (their repo, with template/tokenizer fixes) — not `unsloth-bnb-4bit`; you quantize at load time with `load_in_4bit = True`.

---

## 3. Build the training data

This is 70% of the work. Goal: **1,000–5,000 high-quality QA/conversation rows** in ChatML format, mixing domain data with general data.

### 3.1 Source inventory for SciJava / ImageJ / Fiji

**Core corpus material (raw text → structured QA):**

| Source | Content |
|---|---|
| [scijava/scijava](https://github.com/scijava/scijava) | The Ops monorepo: `scijava-ops-api`/`-spi`/`-engine` (framework mechanics — `OpEnvironment`, `OpBuilder`, `OpInfo`, discovery, adaptation), `scijava-ops-image` (~470 ops with `@implNote op` javadoc: `filter`, `transform`, `pixels`, `segment`, `threshold`, `deconvolve`, `object`, `affine`, `intersect`…), plus the core SciJava components |
| [scijava/scijava-common](https://github.com/scijava/scijava-common) | The legacy (pre-JPMS) framework: `Op`, `OpService`, `ParameterInfo`, `OpParser`, `@Parameter`/`@IntRange` annotations, op metadata — the API most existing code and docs reference |
| [imagej/imagej-ops](https://github.com/imagej/imagej-ops) | The original per-module op library: every op in `ops.filter`, `ops.transform`, `ops.pixels`, `ops.segment`, `ops.threshold`, `ops.deconvolve`, `ops.object`, `ops.affine`, `ops.intersect` with javadoc signatures and parameter defaults |
| [imagej/imagej](https://github.com/imagej/imagej) | ImageJ2 core + Fiji: `Img`, `ImgPlus`, `Dataset`, `LegacyService`, `ScriptService`, `ImageService` — the data-model and service layer under the ops |
| [imagej/imagej.github.io](https://github.com/imagej/imagej.github.io) | The ImageJ documentation site (docs.imagej.net): user guide, macro language reference, scripting docs, "which op for which task" material |
| [fiji/fiji](https://github.com/fiji/fiji) | The Fiji distribution: `pom-scijava`/`pom-fiji`, update-site machinery, bundled plugins — the ecosystem/update-site story |
| [imglib/imglib2](https://github.com/imglib/imglib2) | The data model: `RandomAccessibleInterval`, `Cursor`, axes, views/transforms — source for data-model Q&A |
| [imglib/imglib2-algorithm](https://github.com/imglib/imglib2-algorithm) | Low-level algorithms under the ops: convolution, Gaussian, EDT, connected components, FFT — "what does this op actually do?" answers |
| [flimlib/flimj-ops](https://github.com/flimlib/flimj-ops) | FLIM-specific ops (phasor, lifetime fitting) — niche but a distinct op namespace worth covering |
| [scijava/scripting](https://github.com/scijava/scripting) | Scripting-language support (`scijava-lsp-groovy`, `-jython`, `-ty`): Groovy/Jython/Python idioms for driving `OpService` from scripts |

**Practical harvesting:** clone the repos into a `sources/` folder and pull the
doc sources. This directory is a git repository, so keep the clones (and the
venv) out of git's history via `.gitignore` — appending entries is safe whether
or not the file exists yet:

```bash
# ignore the source clones and the local venv (no commits needed — just
# make sure .gitignore exists and lists them)
touch .gitignore
grep -qxF 'sources/' .gitignore || echo 'sources/' >> .gitignore
grep -qxF '.venv/' .gitignore  || echo '.venv/'  >> .gitignore

# clone each repo into sources/<repo-name>
mkdir -p sources
for repo in \
    scijava/scijava \
    scijava/scijava-common \
    scijava/scripting \
    imagej/imagej-ops \
    imagej/imagej \
    imagej/imagej.github.io \
    fiji/fiji \
    imglib/imglib2 \
    imglib/imglib2-algorithm \
    flimlib/flimj-ops; do
  git clone --depth 1 "https://github.com/${repo}.git" "sources/$(basename "${repo}")"
done
```

> No `git commit`/`git push` anywhere in this workflow — cloning and ignoring is
> the whole of the git interaction. (Pushing the merged model later goes to the
> Hugging Face Hub via `push_to_hub_merged`, not git.)

### 3.2 Target dataset format

Use the **OpenAI ChatML messages format** (what Hugging Face and Unsloth expect after standardization):

```json
{"messages": [{"role": "user", "content": "What does the `ops.filter` category contain, and when would I use it?"}, {"role": "assistant", "content": "The `ops.filter` category groups operations that modify pixel intensities based on their neighbors: convolution, Gaussian blur, median filters, rank filters, dilate/erode, and Laplacian-based edge detection. You reach them via the op service as `ops.filter.gaussian(...)` in Java, `ops.filter.median(radius)` in Groovy, or `run(\"Gaussian Blur...\", ...)` in ImageJ macro..."}]}
```

Rules of thumb from the Unsloth datasets guide:

- **QA/conversation pairs beat raw dumps** for domain knowledge — except code-heavy corpora, where dumping code also works. Your case is a hybrid: keep prose Q&A as the backbone, but include *code* in the answers (Java/Groovy/Python/macro snippets) — that's exactly what an ImageJ expert's answers look like.
- **Minimum 100 rows, prefer 1,000+**; more quality data → better results.
- **Mix in a general dataset** (e.g., `mlabonne/FineTome-100k`, ~5–10% of total rows) so the model doesn't lose general reasoning ability.
- Keep rows **short** (≤ ~800 tokens rendered) to fit your 8 GB budget at `max_seq_length = 1024`.

### 3.3 Content plan — what questions to cover

Write your dataset to cover these buckets (aim for rough balance):

1. **Op service & framework mechanics** (~15%): what an `Op` is, op keys/categories, `OpService` discovery & priority, `OpParser` parameter mapping, `@Parameter`/`@IntRange` annotations, op metadata, how ImageJ2 ops differ from ImageJ `run()` commands, `Img` vs `ImgPlus` vs `RandomAccessible`.
2. **Individual ops walkthroughs** (~30%): for each popular op — signature, parameters with defaults, input/output types, when to use it, examples in Java + Groovy + Python (PyImageJ): `ops.filter.gaussian`, `ops.transform.log`, `ops.pixels.max`, `ops.segment.watershed`, `ops.threshold.otsu`, `ops.object.counter`, `ops.deconvolve.richardsonLucy`, `ops.intersect.roi`, `ops.affine.rotate`, etc.
3. **Task → op mapping** (~15%): "I want to denoise a stack" / "segment nuclei" / "measure particle count" → which ops, in which order, with gotchas (e.g., `img.convert(ImageModel.FLOAT)`, axis ordering XYZ vs ZYX).
4. **Fiji ecosystem** (~20%): update sites, plugin installation, ImageJ macro language vs Jython/BeanShell/Groovy/JRuby, FIJI-specific distributions, `ImageJ`, `IJ`, `IJ1`, `LegacyService`, imp.getStackSize(), `run("Subtract Background...")`, Headless macros, batch processing. Much of this is documented in the **ImageJ wiki** (`imagej.github.io` repo) — user-guide pages, macro reference, plugin docs — so harvest the wiki pages as primary source material here.
5. **Troubleshooting & misconceptions** (~10%): 8-bit vs 32-bit gotchas, LUT vs pixels, why an op returned null, ImageJ2 vs ImageJ confusion. The wiki's FAQ, troubleshooting, and "ImageJ2 vs ImageJ" pages are a rich source: turn each documented pitfall into a question/answer pair (not just a prose dump).
6. **Scripting recipes** (~10%): multi-op pipelines, writing a plugin, registering a service, `OpService` usage from a script, PyImageJ/`scyjava` idioms.

### 3.4 Synthetic generation workflow

Per the datasets guide, generate QA pairs from your harvested source material with a **strong LLM** (GPT-4.5/5-class, Claude, or a large local model — bigger generator = higher quality). You already have an ideal tool: **Qwen Code itself, pointed at the cloned repos**.

1. **Seed with 10+ hand-written examples** per bucket so the generator learns structure and depth.
2. **Generate from source documents**, one document per generation call:

   > You are building a fine-tuning dataset. Using the SciJava op documentation for `ops.transform.log` below, generate 8 ChatML conversation examples where a user asks a question and an expert answers. Cover: basic usage, parameter defaults and ranges, input type requirements and common conversion pitfalls, Java + Groovy + ImageJ-macro equivalents, and one multi-turn follow-up (e.g., comparing log vs sqrt normalization). Answers must be technically accurate to the documentation and include code. Output strict JSON lines: `{"messages": [...]}`.

3. **Generate from wiki pages** (paste page text from the `imagej.github.io` repo): "Turn this wiki documentation page into 2–3 clean conversation examples: a user asks the question the page answers, an expert answers accurately and concisely. Cover the page's key facts and gotchas; fix formatting."
4. **Diversify**: ask the generator to rephrase questions, vary personas (beginner macro user, Java plugin developer, bioimage analyst), and produce negative/contrast examples ("when *not* to use `ops.pixels.max`").
5. **Clean aggressively**: deduplicate, drop hallucinated parameters (spot-check op signatures against the real javadocs!), drop rows where the answer is vague. Quality >> quantity.

A workable pipeline with Qwen Code: one session per source repo/module, prompt it to walk `src/main/java/.../ops/**` and emit ChatML JSONL per op category, then a review pass where you (or a second model) verify op signatures against source.

### 3.5 Assemble and split

```python
# assemble.py — merge domain + general data, split for eval
import json, random
from datasets import load_dataset

rows = []
for path in ["data/scijava_ops.jsonl", "data/fiji_ecosystem.jsonl", "data/wiki_qa.jsonl"]:
    with open(path) as f:
        rows += [json.loads(line) for line in f if line.strip()]

# 8% general-purpose mix-in to preserve general ability
general = load_dataset("mlabonne/FineTome-100k", split="train")
rows += [{"messages": m} for m in random.sample(list(general), k=int(len(rows) * 0.08))]

random.seed(3407)
random.shuffle(rows)
cut = int(len(rows) * 0.95)  # 95/5 train/eval split (small eval for speed)

with open("data/train.jsonl", "w") as f:
    for r in rows[:cut]: f.write(json.dumps(r) + "\n")
with open("data/eval.jsonl", "w") as f:
    for r in rows[cut:]: f.write(json.dumps(r) + "\n")

print(len(rows), "total rows;", cut, "train /", len(rows) - cut, "eval")
```

Sanity checks before training:

- Every row has `messages` with alternating `user`/`assistant`, ending in `assistant`.
- No empty contents, no duplicated questions.
- Render 5 random rows with the chat template and eyeball them (step 4 below does this).

---

## 4. Training script

Save as `train_gemma4_e4b.py`. Adapted from Unsloth's Gemma 4 SFT recipe, tuned for **E4B on 8 GB, text-only, non-thinking template**.

```python
from unsloth import FastModel
import torch

# ---------------------------------------------------------------- load model
model, tokenizer = FastModel.from_pretrained(
    model_name = "unsloth/gemma-4-E4B-it",
    dtype      = None,          # auto-detect (bf16 on Ampere)
    max_seq_length = 1024,      # 8 GB budget; try 2048 if it fits
    load_in_4bit = True,        # QLoRA
    full_finetuning = False,
    # token = "hf_...",         # HF token for the gated download
)

# ---------------------------------------------------------------- LoRA adapters
model = FastModel.get_peft_model(
    model,
    finetune_vision_layers     = False,  # text-only fine-tune
    finetune_language_layers   = True,
    finetune_attention_modules = True,
    finetune_mlp_modules       = True,
    r          = 16,        # 8 works on 8 GB; 16 if dataset is small/precise
    lora_alpha = 16,        # keep alpha == r
    lora_dropout = 0,
    bias = "none",
    random_state = 3407,
)

# ---------------------------------------------------------------- chat template
from unsloth.chat_templates import get_chat_template

tokenizer = get_chat_template(
    tokenizer,
    chat_template = "gemma-4",   # NON-thinking: recommended for E2B/E4B
)

# ---------------------------------------------------------------- dataset
from datasets import load_dataset

dataset = load_dataset("json", data_files={"train": "data/train.jsonl",
                                           "eval":  "data/eval.jsonl"})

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

# inspect a rendered row
print(dataset["train"][0]["text"])

# ---------------------------------------------------------------- trainer
from trl import SFTTrainer, SFTConfig

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset["train"],
    eval_dataset  = dataset["eval"],
    args = SFTConfig(
        dataset_text_field = "text",
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 8,     # effective batch 8
        warmup_steps = 10,
        num_train_epochs = 2,                # swap in after a smoke test
        # max_steps = 60,                    # uncomment for the smoke test
        learning_rate = 1e-4,                # 2e-4 for 60-step tests;
                                             # 2e-5 for long runs
        eval_strategy = "steps",
        eval_steps = 100,
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.001,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
        report_to = "none",
    ),
)

# ---------------------------------------------------------------- mask user turns
# Train only on assistant answers (loss on user prompts ignored)
from unsloth.chat_templates import train_on_responses_only

trainer = train_on_responses_only(
    trainer,
    instruction_part = "<|turn>user\n",
    response_part    = "<|turn>model\n",
)

# verify masking: -100 tokens should be the user turns
tokenizer.decode([tokenizer.pad_token_id if x == -100 else x
                  for x in trainer.train_dataset[0]["labels"]])

# ---------------------------------------------------------------- train
trainer_stats = trainer.train()
```

Notes on the settings:

- **`max_seq_length`**: start at 1024 on the 3070. If VRAM headroom allows (`nvidia-smi` shows < ~7.5 GB used), try 2048. Truncated rows silently lose content — check token lengths of your rendered texts (`len(tokenizer.encode(text))`) and trim long answers if needed.
- **Loss magnitudes — don't panic**: the Gemma 4 guide explicitly says **E2B/E4B loss of 13–15 is perfectly normal** (multimodal-family quirk, shared KV layers). 26B/31B train at 1–3. What matters is that loss *decreases steadily*, not the absolute value. Losses of 100+ suggest a gradient-accumulation accounting issue (fixed in current Unsloth).
- **Learning rate**: `2e-4` for the 60-step smoke test; `1e-4`–`2e-5` for full epoch runs.
- Resume an interrupted run with `trainer.train(resume_from_checkpoint=True)`.

---

## 5. Train & monitor

1. **Smoke test first**: uncomment `max_steps = 60`, comment out `num_train_epochs`. ~10–20 min on the 3070. Confirms the pipeline, template, masking, and VRAM fit.
2. **Watch**: loss should trend down. E4B absolute values of ~13–15 are normal (see above); eval loss should track train loss.
3. **OOM?** (see §8).
4. **Full run**: `num_train_epochs = 2`, `lr = 1e-4`. On a 2k-row dataset expect a few hours on a 3070.

---

## 6. Evaluate

- **Quantitative**: held-out eval loss (already configured). Eval loss diverging upward = overfitting → fewer epochs or lower LR.
- **Manual eval** (the important one for domain knowledge). Build a **golden question set** of 20–30 questions you know the answers to (drawn from your source material, not your generated data) and chat with the model:

```python
from unsloth import FastModel
from transformers import TextStreamer

FastModel.for_inference(model)  # 2x faster inference

messages = [{
    "role": "user",
    "content": "I have a 32-bit float z-stack of nuclei. Walk me through "
               "segmenting them with imagej-ops and counting the objects.",
}]
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
).to("cuda")

_ = model.generate(
    **inputs, max_new_tokens=1024, use_cache=True,
    temperature=1.0, top_p=0.95, top_k=64,   # Gemma 4 recommended sampling
    streamer=TextStreamer(tokenizer, skip_prompt=True),
)
```

Check for: correct op categories and keys, plausible parameter defaults, correct data-model conversions (float for deconvolution, etc.), ImageJ-vs-ImageJ2 disambiguation, and **no regression on general questions** (ask 2–3 non-domain questions too — this catches catastrophic forgetting from the fine-tune).

---

## 7. Save, merge, export

```python
# 1. LoRA adapter only (~100 MB; needs the base model to load)
model.save_pretrained("outputs/gemma4-e4b-scijava-lora")
tokenizer.save_pretrained("outputs/gemma4-e4b-scijava-lora")

# 2. Merge into a standalone 16-bit model
model.save_pretrained_merged(
    "outputs/gemma4-e4b-scijava-merged",
    tokenizer,
    save_method="merged_16bit",
)

# 3. GGUF for local inference (llama.cpp / Ollama / LM Studio)
model.save_pretrained_gguf(
    "outputs/gemma4-e4b-scijava-gguf",
    tokenizer,
    quantization_method="q4_k_m",   # recommended for local; q8_0 = near-lossless
)

# 4. (Optional) push to Hugging Face
model.push_to_hub_merged(
    "your-username/gemma4-e4b-scijava-merged",
    tokenizer,
    save_method="merged_16bit",
    token="hf_...",
)
```

**Serving on your 8 GB machine**: the Q4_K_M GGUF runs in Ollama/llama.cpp with the base-model weights quantized — the E4B GGUF fits comfortably in 8 GB (with KV-cache headroom for moderate context). When testing, keep the **same chat template and EOS token** used in training; mismatches there are the classic cause of malformed output.

---

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| CUDA OOM at load/train | `max_seq_length` 2048→1024; `r` 16→8; close other GPU processes (`nvidia-smi`); confirm `use_gradient_checkpointing="unsloth"` is on (default); last resort → Path B (Colab/Kaggle) |
| Loss explodes to 100+ | Gradient-accumulation accounting — update Unsloth (`uv pip install -U unsloth`); verify `train_on_responses_only` markers match your rendered template |
| Gibberish generation | Chat template / EOS mismatch at inference; use `get_chat_template(tokenizer, "gemma-4")` and `add_generation_prompt=True` |
| Loss flat, no learning | LR too low for the smoke test (use 2e-4 with `max_steps=60`); or masking wiped everything — verify the decode check in §4 |
| Loss → 0 / eval diverges | Overfitting: 1 epoch instead of 2, or lower LR, or more data |
| Model forgets general knowledge | Increase the FineTome mix-in share; add general questions to eval |
| Answer truncation mid-sentence | Rows exceed `max_seq_length` — trim or split long QA pairs |
| `IndexError: list index out of range` in cache at inference | Known Gemma-4 31B/26B-A4B `num_kv_shared_layers` bug — fixed in current Unsloth; update |

---

## 9. Iterate

1. Eval the adapter against the base model side by side (Unsloth Studio has a compare mode; otherwise just chat with both).
2. Feed eval failures back into the dataset: add QA pairs for the missed topics (this is the highest-leverage iteration loop).
3. Combine all datasets and **retrain from the base model in one process** rather than fine-tuning the fine-tune repeatedly.
4. Later upgrades, once the text pipeline is solid:
   - **Vision fine-tuning** (`FastVisionModel`): screenshot → Fiji workflow questions; set `finetune_vision_layers=True`.
   - **GRPO/RL**: reward verifiable answers (e.g., correct op key + parameters). Note: Gemma 4 isn't in vLLM yet → pass `fast_inference=False` to use Unsloth's inference for rollouts.

---

## Appendix: dataset example rows

```json
{"messages": [{"role": "user", "content": "What is an Op in the SciJava Ops framework?"}, {"role": "assistant", "content": "An `Op` (from `org.scijava.ops.spi.Op`) is the unit of computation in the SciJava Ops system: a typed, parameterized algorithm declared on an `OpService`. Ops are discovered at runtime via the service (by category, name, and input/output types), so code can ask for \"an operation that computes a Gaussian blur on an IterableInterval\" without knowing the implementation. Each op carries metadata (categories like `filter` or `transform`, priority, cacheability) and its parameters are mapped by name from any input type via `OpParser`. In practice you use them as `ops.filter.gaussian(input, sigma)` in Java or Groovy — the service resolves the best-matching implementation for your input types."}]}
{"messages": [{"role": "user", "content": "I ran a deconvolution op on my 8-bit RGB stack and got a weird result. What happened?"}, {"role": "assistant", "content": "Deconvolution almost certainly needs floating-point intensities. On an 8-bit (or RGB) input the op either fails to find a matching implementation or produces quantized garbage. Two things to fix: (1) convert first — `img.convert(ImageModel.FLOAT)` in Java, or `ops.pixels.type(img, ImageModel.FLOAT)` — and (2) if your input is RGB, split channels with `ops.transform.splitChannels` (or open with a hyperstack/channel-aware importer), deconvolve per channel, and merge with `ops.transform.mergeChannels`."}, {"role": "user", "content": "Is there a one-liner in ImageJ macro?"}, {"role": "assistant", "content": "In the ImageJ/Fiji macro language the closest equivalents are plugin calls: `run(\"Richardson-Lucy Deconvolution\", ...)` (Fiji's PSF-based plugin, which handles 16-bit/32-bit internally), preceded by `run(\"32-bit\")` if your stack is 8/16-bit. Note the distinction: the macro `run(...)` dispatches ImageJ commands and FIJI plugins, while `ops.deconvolve.richardsonLucy(...)` is the ImageJ2 op service — both exist in Fiji, and which one you get depends on whether you're scripting macro language or Groovy/Jython."}]}
```

---

*Generated 2026-12-22 from the three Unsloth guides above; VRAM figures and code recipes as documented there at retrieval time. Re-check the [Gemma 4 train page](https://unsloth.ai/docs/models/gemma-4/train) before long runs — Unsloth updates these recipes as bugs get fixed.*
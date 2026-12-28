# Gemma 4 smoke test instructions

Smoke test for `train_gemma4.py` (guide §5, step 1): 60 steps, lr 2e-4,
to confirm the pipeline, chat template, masking, and VRAM fit before the
full 3-epoch run.

**Default model: Gemma 4 E2B** (`~/workspaces/llm/safetensor/gemma_4/base/E2B`,
9.6 GB bf16). E4B does not fit the 8 GB card locally — run it later via
`--model` when hardware allows (cloud, or a bigger local GPU).

## 1. Stop llama-server, free system RAM

llama-server holds 7.1 GB of the 8 GB VRAM. Verify:

```bash
nvidia-smi   # should show < 1 GB used, no compute apps
```

The script loads with `offload_layers="auto"` as a safety net: if the
checkpoint does not fit in free VRAM, layers that do not fit stay in
host RAM and stream into the GPU during training. E2B is much smaller
than E4B, so it may fit entirely on the GPU — in which case the offload
path is never used and no extra system RAM is needed. Still close
browser and desktop apps first and check:

```bash
free -h      # want ≥ 20 GiB in the "available" column if offloading kicks in
```

Only ~4 GiB of swap exists, so running out of RAM means heavy thrashing
or an OOM kill, not a slow run.

## 2. Run the smoke test

From a tmux pane, since it takes a while:

```bash
cd ~/repos/loci/llm-finetune
.venv/bin/python train_gemma4.py --smoke 2>&1 | tee smoke.log
```

## 3. What to expect, in order

| Phase | What you'll see |
|---|---|
| Load (~2–5 min) | Unsloth banner, 4-bit quantization of the 9.6 GB bf16 E2B model; heavy RAM/disk I/O first, then quiet |
| VRAM line | `VRAM: ~7.9 GB free of 8.2 GB` — **if < 7 GB, stop and find the squatter**. E2B 4-bit leaves more headroom than E4B did |
| Token stats | `rendered tokens: … max=…` — expect max ≈ 500–600; a WARNING here means truncation (the dataset looked safe: ~420 est) |
| Rendered row 0 | A Gemma-formatted `<|turn>user\n…<turn|>\n<|turn>model\n…` block |
| Masking check | `N/… tokens masked` — N should be roughly the user-turn share (~10–20%), and the decoded text shows the full row (masked tokens aren't gone, just excluded from loss) |
| Training | 60 steps, batch 1 × accum 8 ≈ 0.6 epochs (755 train rows). Loss starts ~4.5 (observed 2026-12-27); what matters is a steady downward trend and an `eval_loss` near the final train loss |
| End | `trainer_stats` dict + `adapter saved to outputs/e2b-scijava-lora` (path derived from the model dir name) |

Timing: observed 2026-12-27 — smoke: 60 steps in ~3 min (~2.2 s/it);
full 2-epoch run: 190 steps in 7:19 (~2.3 s/it), because only the
embedding is host-resident (decoder layers stay on the GPU). A full run
(285 steps at 3 epochs) should take ~11 min. If decoder layers ever end
up streamed over PCIe, budget 30–60 min instead.

## 4. If it OOMs

Guide §8, in order:

1. `r=16→8` in `get_peft_model`
2. `max_seq_length=1024→768`
3. Make sure no browser/hardware-acceleration is eating VRAM

## 5. Smoke passes → full run

1. Restart llama-server with the usual command.
2. Launch the full run (`--smoke` dropped: 3 epochs, lr 1e-4 — ~11 min
   at the observed ~2.3 s/it; drop stale `outputs/checkpoint-*` dirs
   first so an old checkpoint can't be resumed by accident).
   The server must be down *during* the full run too, so sequence it as:
   **server down → smoke → full run → server back up.**

## 6. Review

Paste the output (or `smoke.log`) for review: check the loss curve, masking
numbers, and VRAM headroom before committing to the full run.
# Gemma 4 E4B smoke test instructions

Smoke test for `train_gemma4_e4b.py` (guide §5, step 1): 60 steps, lr 2e-4,
to confirm the pipeline, chat template, masking, and VRAM fit before the
full 2-epoch run.

## 1. Stop llama-server

It holds 7.1 GB of the 8 GB VRAM. Verify:

```bash
nvidia-smi   # should show < 1 GB used, no compute apps
```

## 2. Run the smoke test

From a tmux pane, since it takes a while:

```bash
cd ~/repos/loci/llm-finetune
.venv/bin/python train_gemma4_e4b.py --smoke 2>&1 | tee smoke.log
```

## 3. What to expect, in order

| Phase | What you'll see |
|---|---|
| Load (~2–5 min) | Unsloth banner, 4-bit quantization of the 16 GB bf16 model; heavy RAM/disk I/O first, then quiet |
| VRAM line | `VRAM: ~7.9 GB free of 8.2 GB` — **if < 7 GB, stop and find the squatter** |
| Token stats | `rendered tokens: … max=…` — expect max ≈ 500–600; a WARNING here means truncation (the dataset looked safe: ~420 est) |
| Rendered row 0 | A Gemma-formatted `<|turn>user\n…<turn|>\n<|turn>model\n…` block |
| Masking check | `N/… tokens masked` — N should be roughly the user-turn share (~10–20%), and the decoded text shows the full row (masked tokens aren't gone, just excluded from loss) |
| Training | 60 steps, batch 1 × accum 8 ≈ 1.5 epochs. **Loss starting at 13–15 is normal for E4B** (multimodal-family quirk) — what matters is a steady downward trend |
| End | `trainer_stats` dict + `adapter saved to outputs/gemma4-e4b-scijava-lora` |

Timing: the guide's 10–20 min was a desktop 3070; the 2000 Ada laptop is
slower — budget **20–40 min**.

## 4. If it OOMs

Guide §8, in order:

1. `r=16→8` in `get_peft_model`
2. `max_seq_length=1024→768`
3. Make sure no browser/hardware-acceleration is eating VRAM

## 5. Smoke passes → full run

1. Restart llama-server with the usual command.
2. Launch the full run (`--smoke` dropped: 2 epochs, lr 1e-4 — a few hours).
   The server must be down *during* the full run too, so sequence it as:
   **server down → smoke → full run → server back up.**

## 6. Review

Paste the output (or `smoke.log`) for review: check the loss curve, masking
numbers, and VRAM headroom before committing to the full run.
---
name: finetune_report
description: Consume the three logs of one fine-tuning cycle in this repo — the training log (full.log), the adapter probe log (lora-adapter.log), and the base probe log (lora-base.log) — and produce a self-contained HTML evaluation report: verdict banner, per-probe score bars, training loss curve, failure-mode cards, probe-by-probe comparison, hypothesis verdict, next steps, evidence appendix. Model-agnostic: model/adapter paths and probe labels are read from the logs, never hardcoded. Harness agnostic (Qwen Code, Claude Code, Codex, etc.). Use when the user invokes /finetune_report [training-log] [adapter-log] [base-log] or asks for a report on fine-tuning / LoRA test results.
---

# Finetune Report

Turn one fine-tuning cycle's logs into a **self-contained HTML evaluation
report**. The report is a decision tool with two halves: the training loss
curve says whether the run was *healthy*; the probe answers say whether the
fine-tune actually taught the model anything. Both halves belong in every
report — a healthy curve with a failing probe suite is the most common
outcome on small datasets, and the report exists to diagnose exactly that.

The visual theme (colors, ☀/☾ toggle, sticky TOC + scrollspy) is the
`explain-fn` theme; the section structure is the LoRA test report template
shipped alongside this file.

## Invocation

`/finetune_report [training-log] [adapter-log] [base-log]`

- `[training-log]` — default `full.log` at the repo root: HF Trainer /
  Unsloth stdout from `train_gemma4.py`.
- `[adapter-log]` — default `lora-adapter.log`: probe output from
  `test_lora.py` with the adapter loaded.
- `[base-log]` — default `lora-base.log`: the same probes against the
  un-adapted base model (`--base`).

Paths resolve against the repo root. Output file: `finetune-report.html`
next to the logs, unless the user names one.

Degradation — adapt, don't fail, don't ask:

- **No adapter log** → drop §1, §3–§6 probe content; report training health
  only (§2 + appendix).
- **No base log** → drop base bars, the base column, and the vs-base
  comparison; the report becomes adapter-only.
- **No training log** → skip §2 (loss curve); probe report only.
- Renumber sections and re-sync the TOC whenever a section is dropped.

## The logs' contract (parse targets)

**Model-agnostic rule:** never hardcode model names, adapter paths, probe
labels, or scores in the template — every fact in the report comes from the
logs. The `mode:` line of each probe log is the source of truth for which
adapter and base ran; quote it verbatim in the appendix and footer.

### Training log (`full.log`)

HF Trainer / Unsloth stdout. Parse targets:

- Per-step dicts: `{'loss': '4.478', 'grad_norm': ..., 'learning_rate': ...,
  'epoch': ...}` — one per training step, in order.
- Eval lines carrying `'eval_loss': '<value>'` with a `global_step`.
- Final stats: `train_runtime`, `train_loss`, `total_flos`.
- Banner facts: model name/path, dataset row counts, `num_epochs`, effective
  batch size, rendered token count, library versions (Unsloth, transformers,
  torch, GPU).

Parsing recipe (run from the repo root; adjust paths as needed):

```python
import re
text = open("full.log").read()
losses = [float(x) for x in re.findall(r"'loss': '([\d.]+)'", text)]
evals  = [float(x) for x in re.findall(r"'eval_loss': '([\d.]+)'", text)]
runtime = re.search(r"train_runtime[^\d]*([\d.]+)", text)
train_loss = re.search(r"train_loss[^\d]*([\d.]+)", text)
# steps per epoch: last per-step dict's 'epoch' value, floored, or
# global_step / num_epochs from the banner.
```

Steps per epoch come from the per-step `epoch` field (the final value
floored) or from `global_step / num_epochs` in the banner. Cross-check:
`len(losses)` should equal the final `global_step`.

### Probe logs (`lora-adapter.log`, `lora-base.log`)

`test_lora.py` output:

```
mode: adapter outputs/<model>-scijava-lora on base <model-path>
VRAM: X.X GB free of Y.Y GB

=== [ops mechanics] How do I run...
<answer text, possibly multi-line>

=== [canary (in training data)] What are...
<answer>

done.
```

Parse targets:

- Header lines `mode:` and `VRAM:` — quote verbatim in the appendix.
- Probe blocks: `=== [<label>] <prompt>` starts a block; the answer is every
  line until the next `===` or the trailing `done.`. Probe labels come from
  `test_lora.py`'s `PROBES` list or custom `--prompt` values — read them
  from the log, never from memory.
- Truncation: answers are cut at `--max-new-tokens` (default 300). Flag any
  answer that ends mid-sentence as truncated, not as a failure.

## Harness detection

Detect the harness in this order:

1. `QWEN_CODE` environment variable is set → Qwen Code.
2. The session tool list contains Qwen-specific tools (`artifact`,
   `ask_user_question`, `read_file`, `write_file`, `edit`, `grep_search`,
   `glob`, `run_shell_command`, `tool_search`, `web_fetch`) → Qwen Code.
3. Session context (system prompt, working directory) identifies another
   harness → map capabilities accordingly.
4. Otherwise → generic; assume shell + file tools, skip publish steps.

Capability mapping:

| Capability   | Qwen Code          | Generic fallback            |
| ------------ | ------------------ | --------------------------- |
| Content search | `grep_search`    | shell `grep`                |
| Filename search | `glob`           | shell `find`                |
| Read file    | `read_file`        | shell `cat` / harness read  |
| Write file   | `write_file`       | shell redirect / heredoc    |
| Publish HTML | `artifact` tool    | skip (report the file path) |

## Workflow

### 1. Locate the logs

Resolve the three paths against the repo root and read them in full (the
training log is ~300 lines, probe logs a few hundred; use offset/limit reads
if a log is unusually large). If a default path is missing, glob for
plausible alternatives (`*.log`) and mention what was used; apply the
degradation rules above rather than stopping.

### 2. Parse the training log

Extract, with the recipe above: the per-step loss series, eval markers
(value + global_step), `train_runtime` / `train_loss` / final `global_step`,
and the banner facts (model, dataset rows, epochs, effective batch, steps
per epoch, versions, GPU). Compute: total steps, raw min/max loss, the
start → floor trajectory, and the eval_loss progression (still improving ⇒
coverage-limited, not saturated).

### 3. Parse the probe logs

For each probe log: the `mode:` / `VRAM:` header lines, then every probe
block in order (label, prompt, full answer). Record which probes exist and
in what order — the report's rows follow log order. Note truncations.

### 4. Score the probes

Read every adapter answer against its base counterpart and assign a
qualitative score per (probe, side) on a 0–10 scale:

- **0** — off-target or actively misleading.
- **5** — partially useful; right idea, wrong details.
- **10** — correct, concrete, and complete.

Classify badge thresholds: **≥ 7 PASS**, **4–6 PARTIAL**, **≤ 3 FAIL**.

Then identify failure modes (2–4 cards for §3), each with real examples
quoted from the logs:

- **Repetition / degeneration loops** — quote the loop; note that greedy
  decoding (`do_sample=False`) on small models inflates these.
- **Hallucinated APIs / facts stated confidently** — the knowledge signal;
  a confident wrong answer is *not* a decoding artifact.
- **Factual errors and self-contradictions** — cite both sides.
- **Canary failure** — if a probe's content is verbatim in the training data
  (the `canary (in training data)` probe) and the adapter did not reproduce
  it, that is the decisive signal for the §6 hypothesis verdict.

### 5. Build the visualizations

- **Score bars (§1):** one `.row` per probe in log order; bar width =
  `score / 10 * 100%` on each side; drop the base bar if no base log.
- **Loss curve (§2):** fill the `renderLossChart` call in the template's
  REPORT-SPECIFIC region with the parsed series — the renderer computes
  gridlines, ticks, epoch boundaries, the 10-step moving average, and eval
  markers itself. Do **not** hand-compute SVG coordinates. Verify the
  y-domain covers the raw minimum (the renderer pads automatically).
- dataviz spirit: restrained palette (accent = adapter/train, orange =
  base/eval), muted gridlines, direct labels over legends, no chartjunk.

### 6. Write the HTML from the template

**Mandatory:** copy `template.html` from this skill's directory (resolve the
absolute path from the skill base directory) to the output path, then
customize in place.

- Fill **every** `PLACEHOLDER` marker. No `PLACEHOLDER` may survive into the
  final report — grep the finished file for `PLACEHOLDER` to confirm before
  reporting done.
- Keep the theme machinery intact: the `:root` / `[data-theme="dark"]`
  variables, the ☀/☾ toggle, the pre-paint script (storage key
  `finetune-report-theme`), the sticky TOC + scrollspy.
- Keep the TOC in sync with the actual `h2` ids; renumber if sections were
  dropped by degradation.
- Self-contained: must open from `file://` with no server, no external
  fonts, scripts, or stylesheets. Responsive (the template's media queries
  cover this).
- Writing rules: the verdict banner states the headline conclusion first;
  log quotes are verbatim excerpts, lightly trimmed, repetition loops
  collapsed to `[repeats ~N×]`; every number in the report must be
  traceable to a log; prose is direct, no marketing voice.

### 7. Report

Reply with: the headline verdict (one paragraph), probe totals
(adapter X/Y vs base X'/Y'), the loss-curve summary, and the output path.
Under Qwen Code, publish the report with the `artifact` tool; under other
harnesses, just report the path. **Do not `git add` or commit** — Edward
commits himself.

## Refinement loop

When the user asks for changes (another epoch's log, a different probe set,
a re-scored section), edit the existing report in place rather than
regenerating from scratch: re-run the affected workflow step, keep TOC and
section numbering consistent, and re-grep for `PLACEHOLDER` after the edit.

## Quality bar

- Built from `template.html`; theme toggle, pre-paint script, scrollspy, and
  TOC intact; zero `PLACEHOLDER` markers in the final file.
- Every probe scored on both sides (or base explicitly noted as absent);
  badge thresholds applied consistently.
- Loss curve rendered from the parsed series via `renderLossChart`; y-domain
  covers the raw minimum; eval markers directly labeled.
- Every failure-mode card carries verbatim evidence, mirrored in the §8
  appendix excerpts.
- The canary probe, if present, gets explicit treatment in §4 and §6.
- Model/adapter paths quoted from the logs' `mode:` lines — nothing
  hardcoded.
- Opens from `file://` with zero external requests; renders correctly in
  both light and dark theme.
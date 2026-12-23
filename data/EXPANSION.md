# Dataset expansion plan

Handoff notes for growing `data/` beyond the first pass. Read this together with
`gemma4-e4b-scijava-finetune-guide.md` §3 before starting a new session.

## State after pass 1 (2026-12-23)

- **338 rows** across 13 part files in `data/parts/`; `assemble.py` re-stages them
  into `data/scijava_ops.jsonl` (216), `data/fiji_ecosystem.jsonl` (90),
  `data/wiki_qa.jsonl` (32), then shuffles (`random.seed(3407)`) and splits
  95/5 into `train.jsonl` (321) / `eval.jsonl` (17). No FineTome mix-in (Edward's
  decision, 2026-12-22).
- Bucket balance: framework 34 · ops 90 · task-mapping 48 · ecosystem 49 ·
  troubleshooting 41 · scripting 44 · wiki 32.

## Mechanics (how a pass works)

1. **`data/parts/*.jsonl` is the source of truth.** Never edit the three assembled
   files or train/eval directly — add or edit part files, then re-run
   `.venv/bin/python assemble.py` (idempotent; re-stages everything).
2. **Write ≤ ~20 rows per `write_file` call** (roughly 2–3 KB per row is fine, but
   single huge writes have been interrupted before). Name batches `<bucket>_<a|b|c>.jsonl`.
3. **Questions must be globally unique.** `assemble.py` asserts no duplicates
   (whitespace-normalized, lowercased). New passes should mine *new material*,
   not rephrase existing questions.
4. Row format is exactly two messages, user → assistant:

   ```json
   {"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
   ```

5. Keep answers ≤ ~3,000 chars (~800 rendered tokens at `max_seq_length=1024`).

## Validation snippet (run after every pass)

```bash
.venv/bin/python - <<'EOF'
import json, glob, re
from collections import Counter
all_rows, qs, total = [], Counter(), 0
for f in sorted(glob.glob("data/parts/*.jsonl")):
    lines = [l for l in open(f) if l.strip()]
    bad, maxlen = [], 0
    for i, line in enumerate(lines, 1):
        try:
            row = json.loads(line); msgs = row["messages"]
            if msgs[0]["role"] != "user": bad.append((i, "first"))
            if msgs[-1]["role"] != "assistant": bad.append((i, "last"))
            if len(msgs) != 2: bad.append((i, f"len={len(msgs)}"))
            if not msgs[0]["content"].strip() or not msgs[-1]["content"].strip():
                bad.append((i, "empty"))
            qs[re.sub(r"\s+", " ", msgs[0]["content"].strip().lower())] += 1
            all_rows.append((f, i, msgs)); maxlen = max(maxlen, len(msgs[-1]["content"]))
        except Exception as e:
            bad.append((i, f"parse:{e}"))
    total += len(lines)
    print(f"{f}: {len(lines)} rows, max answer {maxlen} chars, {bad or 'OK'}")
print("TOTAL:", total)
print("DUPS:", {q: c for q, c in qs.items() if c > 1} or "none")
print("LONG:", [(f, i, len(m[-1]['content'])) for f, i, m in all_rows
                if len(m[-1]['content']) > 3200] or "none")
EOF
```

## Where the remaining material is

### Unmined wiki pages (`sources/imagej.github.io/_pages/`)

- `develop/`: `writing-ops.md`, `tips.md`, `rois.md`, `plugins.md`,
  `ij1-ij2-cheat-sheet.md`, `building-a-pom.md`, `uploading-plugins.md`,
  `formats.md`, `kotlin.md`, `gradle.md`, `eclipse.md`, `ij1-plugins.md`,
  `improving-the-code.md`, `dotfiles.md`, `cpp-tips.md`, `native-libraries.md`.
- `learn/` and the main `develop/` set are fully mined (pass 1).

### Op-name coverage gap (bucket 2, currently 90 rows)

323 files carry `@implNote op names=` in `sources/scijava/scijava-ops-image`.
Pass 1 covered filter (29), threshold (27), morphology/segmentation (~28).
Untouched categories: math (67), transform (34), features (34), create (32),
geom (30), stats (29), convert (21), imageMoments (28), logic (12).
Grep the javadoc of each op for the description, then write
"How do I X with SciJava Ops?" + Java/Groovy/Python call examples.

### Source repos not yet deeply mined

- `sources/fiji/fiji` — bin scripts, `config/`, pom/dependency structure.
- `sources/imglib2/imglib2` — `Views`, `Cursor`/`Img`/`RandomAccessible`,
  `OutOfBoundsFactory`, `Axes` (bucket 1/2 fodder).
- `sources/imglib2-algorithm` — imgal-style algorithm implementations vs ops.
- `sources/flimj-ops/flimj-ops` — FLIM ops namespace.
- `sources/scijava-common` — LogService, CommandService, ModuleService, prefs.
- `sources/scripting` — scijava-lsp(-groovy/-jython/-ty), BeanShell, Jython, JRuby.
- `sources/imagej-ops/imagej-ops` — legacy `ops.*` namespace rows for
  namespace-migration Q&A.

### Bucket growth targets for a second pass (~700–900 rows total)

| bucket | now | target | add via |
|---|---:|---:|---|
| 1 framework | 34 | 70 | scijava-common, discovery, function, concurrent, imglib2 |
| 2 ops | 90 | 220 | math/transform/features/create/geom/stats/convert op javadocs |
| 3 task-mapping | 48 | 110 | more task→op combos, scripting languages |
| 4 ecosystem | 49 | 100 | unmined learn/develop pages, fiji repo |
| 5 troubleshooting | 41 | 90 | debugging/profiling/native-libraries/cpp-tips pages |
| 6 scripting | 44 | 100 | scripting repo, ij1-ij2-cheat-sheet, rois, kotlin |

## Housekeeping

- Row counts: use the Python snippet, **not `wc -l`** (files may lack trailing
  newlines; `wc -l` undercounts).
- Large parallel `read_file` batches truncate into
  `~/.qwen/tmp/<session>/tool-results/send-boundary-*.txt` artifacts — follow the
  exact path in the truncation notice; re-reads can produce second-level
  artifacts the same way.
- Git: the agent stages nothing and commits nothing — Edward's alone.
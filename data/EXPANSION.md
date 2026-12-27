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

## State after pass 2 (2026-12-25)

- **656 rows** across 27 part files in `data/parts/`; `assemble.py` re-stages them
  into `data/scijava_ops.jsonl` (433), `data/fiji_ecosystem.jsonl` (191),
  `data/wiki_qa.jsonl` (32), then shuffles (`random.seed(3407)`) and splits
  95/5 into `train.jsonl` (623) / `eval.jsonl` (33). Validation snippet:
  TOTAL 656, DUPS none, LONG none.
- Bucket balance: framework 54 · ops 170 · task-mapping 110 · ecosystem 102 ·
  troubleshooting 89 · scripting 99 · wiki 32.
- 14 new part files: `ops_framework_b` (12), `ops_framework_b2` (8),
  `ops_math` (11), `ops_math_b` (8), `ops_transform` (16), `ops_features` (10),
  `ops_create_geom` (12), `ops_stats` (8), `ops_convert_logic` (8),
  `ops_imagemoments` (7), `ecosystem_c` (53), `troubleshooting_c` (48),
  `scripting_c` (55), `task_mapping_b` (62).
- Vs the pass-2 targets: task-mapping 110/110 · ecosystem 102/100 ·
  scripting 99/~100 · troubleshooting 89/~90 — all met. **Shortfalls:
  ops 170/~220 and framework 54/~70** (the ops/framework mining passes came in
  under their ~130/~36-row estimates). Total 656 is slightly below the 700–900
  band; a small ops/framework depth pass would close the gap (see the
  op-name coverage note below for what's still thin).
- Material mined in pass 2: the untouched `@implNote op names=` categories
  (math/transform/features/create/geom/stats/convert/logic/imageMoments),
  scijava-common + scijava utilities (framework parts), the `scripting` repo
  (scijava-lsp + per-language modules + script-editor), the wiki pages
  `rois.md`/`kotlin.md`/`gradle.md`/`writing-ops.md`/`ij1-ij2-cheat-sheet.md`
  and the ecosystem/troubleshooting backlog pages, and task→op combo rows
  across Groovy/Python/BeanShell.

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

### Remaining unmined wiki pages (`sources/imagej.github.io/_pages/`)

- `develop/`: `eclipse.md`, `dotfiles.md`, `beginners-guide.md`,
  `plugin-architecture.md`, `plugin-design-guidelines.md`, `tensorflow.md`,
  `javassist.md`, `maven-and-eclipse.md`, and the IDE pages (`ides.md`,
  `intellij.md`, `netbeans.md`, `javafx.md`, `supported-compilers.md`).
- Pass 2 mined the rest of the pass-1 backlog (`plugins.md`,
  `building-a-pom.md`, `uploading-plugins.md`, `formats.md`, `ij1-plugins.md`,
  `native-libraries.md`, `cpp-tips.md`, `improving-the-code.md`, `tips.md`,
  `ij1-ij2-cheat-sheet.md`, `rois.md`, `kotlin.md`, `gradle.md`,
  `writing-ops.md`). `learn/` and the main `develop/` set were mined in pass 1.

### Op-name coverage (bucket 2, currently 170 rows)

323 files carry `@implNote op names=` in `sources/scijava/scijava-ops-image`.
Pass 1 covered filter (29), threshold (27), morphology/segmentation (~28).
Pass 2 covered the remaining categories at reduced depth: math
(`ops_math`+`ops_math_b`, 19 rows), transform (16), features (10),
create/geom (`ops_create_geom`, 12), stats (8), convert/logic
(`ops_convert_logic`, 8), imageMoments (7). The remaining gap is **depth, not
categories** — e.g. ~8 stats rows against 29 stats op files, ~19 math rows
against 67 math op files. To deepen: grep the javadoc of each op for the
description, then write "How do I X with SciJava Ops?" + Java/Groovy/Python
call examples, grouping 8–12 ops per row where they share a theme.

### Source repos not yet deeply mined

- `sources/imglib2-algorithm` — imgal-style algorithm implementations vs ops.
- `sources/flimj-ops/flimj-ops` — FLIM ops namespace.
- `sources/imagej-ops/imagej-ops` — legacy `ops.*` namespace rows for
  namespace-migration Q&A.
- Mined in pass 2: `sources/scijava-common` + `sources/scijava` utilities
  (framework parts), `sources/scripting` (scripting_c), `sources/fiji/fiji`
  bin/pom structure (ecosystem_c), `sources/imglib2/imglib2` core concepts
  (framework parts).

### Bucket growth — pass-2 targets vs actuals (338 → 656 rows)

| bucket | pass 1 | target | pass 2 | result |
|---|---:|---:|---:|---|
| 1 framework | 34 | 70 | 54 | short 16 |
| 2 ops | 90 | 220 | 170 | short 50 |
| 3 task-mapping | 48 | 110 | 110 | met |
| 4 ecosystem | 49 | 100 | 102 | met |
| 5 troubleshooting | 41 | 90 | 89 | met (~) |
| 6 scripting | 44 | 100 | 99 | met (~) |
| wiki | 32 | — | 32 | no target |

(Mining methods per bucket are recorded in "State after pass 2" above.)

## Housekeeping

- Row counts: use the Python snippet, **not `wc -l`** (files may lack trailing
  newlines; `wc -l` undercounts).
- Large parallel `read_file` batches truncate into
  `~/.qwen/tmp/<session>/tool-results/send-boundary-*.txt` artifacts — follow the
  exact path in the truncation notice; re-reads can produce second-level
  artifacts the same way.
- Git: the agent stages nothing and commits nothing — Edward's alone.
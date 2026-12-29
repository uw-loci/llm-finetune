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

## State after pass 3 (2026-12-27)

- **795 rows** across 38 part files in `data/parts/`; `assemble.py` re-stages them
  into `data/scijava_ops.jsonl` (512), `data/fiji_ecosystem.jsonl` (251),
  `data/wiki_qa.jsonl` (32), then shuffles (`random.seed(3407)`) and splits
  95/5 into `train.jsonl` (755) / `eval.jsonl` (40). Validation snippet:
  TOTAL 795, DUPS none, LONG none.
- Bucket balance: framework 81 · ops 222 · task-mapping 110 · ecosystem 162 ·
  troubleshooting 89 · scripting 99 · wiki 32.
- 11 new part files: `ops_threshold_b` (5), `ops_morph_b` (8), `ops_depth` (11),
  `ops_framework_c` (17), `ops_flimj` (10), `imglib_algorithm` (18),
  `ops_framework_legacy` (10), `ecosystem_d` (13), `ecosystem_e` (14),
  `ecosystem_f` (13), `ecosystem_g` (20).
- Vs the pass-2 shortfalls: **ops 170 → 222 (+52)** and **framework 54 → 81
  (+27)** — both gaps closed; total 795 lands inside the pass-2-era 700–900 band
  but is still below the guide's 1,000–5,000-row goal (Path A local QLoRA at
  `max_seq_length=1024` is feasible up to ~2k short rows, so 795 is trainable —
  a pass 4 would add breadth/depth headroom, not feasibility).
- The 13-page `develop/` wiki backlog is now fully mined (ecosystem_d–g, 60 rows
  vs the 60–95 estimate): IJ1 plugin architecture & design guidelines (d),
  Eclipse + m2e (e), IntelliJ/NetBeans/IDE-choice/dotfiles/supported-compilers
  (f), beginner's guide + javassist + tensorflow + javafx (g). Overlap checks
  were run against wiki_qa_a:8 (GenericDialog), wiki_qa_a:14 (IntelliJ setup),
  wiki_qa_b:14 (Javassist overview), ecosystem_c:12/13/21 before writing.
- Material mined in pass 3: scijava-ops-image morphology depth (Table2Ds,
  thinning strategies, BlackTopHat), the 18 previously uncovered op files
  (ops_depth: complexConjugateMultiply, shearView, padInputFFT family,
  create.labelingMapping, image.ascii, distanceTransform, deconvolve,
  topology), scijava-common services (framework_c: Pref/Parse/App/Plugin/
  Thread/Text/Options services, Validated, Context, Gateway, ObjectService,
  Named/Identifiable/Versioned/Locatable, CacheService, Service contracts,
  plugin starter kit), both FLIM generations (flimj-ops legacy +
  scijava-ops-flim, incl. FitParams/FitResults/FitWorker and the migration
  diff), imglib2-algorithm in full (18 rows across all packages), the legacy
  imagej-ops tree (35 namespaces + the legacy-only internals: coloc, help,
  lookup/eval, join, linalg, identity, cached/bufferfactories, special,
  Contingent/Environmental/CustomOpEnvironment).
- Verification discipline held: every API/op signature checked against the
  vendored sources before writing; two false claims caught post-write and fixed
  (ImgMath↔Parsington in the eval row; the imglib2 `Identity` type-class
  claim in the identity row — no such type exists in the vendored imglib2).

## State after pass 4 (2026-12-29)

- **1013 rows** across 46 part files in `data/parts/`; `assemble.py` re-stages them
  into `data/scijava_ops.jsonl` (730), `data/fiji_ecosystem.jsonl` (251),
  `data/wiki_qa.jsonl` (32), then shuffles (`random.seed(3407)`) and splits
  95/5 into `train.jsonl` (962) / `eval.jsonl` (51). Validation: TOTAL 1013,
  DUPS none, LONG none (max new-file answer 1459 chars).
- Motivation: the 2-epoch QLoRA run + probe test showed the adapter learned
  domain voice but not facts (repetition loops, hallucinated APIs, failed
  canary) — coverage, not hardware, was the bottleneck. Pass 4 targeted
  script generation (the user-facing goal) and anti-hallucination facts.
- 8 new part files, +218 rows:
  - **Script-generation corpus (WS1, 158 rows)**: `scriptgen_groovy` (40 —
    ops-first Groovy: OpEnvironment, filter.mean+Nil, Computer/Function/inplace,
    adaptation/conversion, @OpDependency, progress, parallelism, #@ parameters,
    GenericDialog(Plus), PrefService), `scriptgen_jython` (40 — PyImageJ-era
    Jython: ramp/watershed/ParticleAnalyzer, VirtualStack/BFVirtualStack,
    Bio-Formats LIF import, Weaver.inline/method, headless sys.argv,
    auto-imports, 3rd-party jars), `scriptgen_macro` (39 — verified macros:
    resize/split-merge/normalize, ROI manager loops, Action Tools, exec +
    WaitForCompletion, eval/call restrictions, AutoRun, bitwise packing,
    File[] parameters), `scriptgen_python` (20 — PyImageJ/scyjava: gateways,
    out= Computer syntax, StarDist/Cellpose templates, ROI conversion, env
    pins), `scriptgen_bean` (19 — BeanShell: templates, type enforcement,
    popup menus, Command Launcher, CIELAB threads, YCbCr composites).
  - **Canonical/anti-hallucination (WS2, 60 rows)**: `canonical_a` (20 —
    Updater db.xml DTD + CLI, full OpEnvironment surface, the
    get()/getOp()/opListing() non-API, op exceptions with verbatim javadocs,
    per-language ops invocation), `canonical_b` (20 — script parameters in
    depth: choices/MESSAGE/visibility/persist, headless quoting, widget
    table, GStrings, WindowManager patterns, JS anonymous interfaces and
    load() libraries), `canonical_c` (20 — filter.gauss/filter.dog internals
    from scijava-ops-image, @OpDependency arity matching + engine exceptions,
    Hints API + setDefaultHints thread-safety, SCIFIO roles/limits,
    legacy-vs-modern op registration).
- Material mined: the `scripting/` wiki pages in full (jython examples ~2055
  lines, macro, beanshell, groovy, javascript, generic-dialog, auto-imports,
  parameters, headless, batch, user-input, comparisons), fiji-repo example
  scripts (.ijm/.bsh/.py/.js/.groovy), `scijava-ops-tutorial` (13 Java files +
  SciJavaOps.ipynb), the PyImageJ CellposeStarDist template, updater docs
  (updaterv1/v2 + db.xml), scijava-ops-api/engine sources (OpEnvironment,
  OpInfo, Hints, exceptions.impl), scijava-ops-image gauss/dog/watershed
  internals, `libs/scifio.md`.
- **WS3 repairs**: `scripting_b` row 8 opListing fix (earlier session) plus a
  full dangling-cross-reference sweep (this session): ~223 rows in old parts
  referenced "the X row" — meaningless to a flat QA trainer. Fixed in 5 passes
  (regex neutralization + ~180 reviewed explicit rewrites across 20 files);
  final scan: 0 remaining cross-row references. Four pre-existing text
  corruptions repaired along the way (truncated sentences and an unbalanced
  paren in task_mapping_b:42/49/59, ops_morph_b:3, ops_threshold_b:1).
  External pointers (wiki pages, READMEs) were kept — only dataset-row
  references were dangling.
- Still open for a pass 5 (toward the 2,000+ goal): the stats/math op-file
  tails (stats ~8 rows vs 29 op files; math ~19 vs 67 — group 8–12 ops per
  row by theme), remaining `develop/` wiki pages (`command-line`, `logging`,
  `debugging`, `profiling`, `javadoc`, `source`, `wish-list`, `maven`,
  `github`, `debian-notes`, `using-weka`, `ij1-unit-tests`,
  `debugging-exercises`), `sources/pom-scijava` and `sources/scijava-scripts`
  internals.
- Retraining notes (out of dataset scope): eval loss was still improving at
  2 epochs — budget ≥3; re-test with sampling + a ≥600-token generation cap;
  the run used the E2B base while the guide targets E4B.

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

- **Pass 3 mined the last 13-page `develop/` backlog** (`eclipse.md`,
  `dotfiles.md`, `beginners-guide.md`, `plugin-architecture.md`,
  `plugin-design-guidelines.md`, `tensorflow.md`, `javassist.md`,
  `maven-and-eclipse.md`, `ides.md`, `intellij.md`, `netbeans.md`, `javafx.md`,
  `supported-compilers.md`) → `ecosystem_d`–`ecosystem_g` (60 rows).
- Pass 2 mined the rest of the pass-1 backlog (`plugins.md`,
  `building-a-pom.md`, `uploading-plugins.md`, `formats.md`, `ij1-plugins.md`,
  `native-libraries.md`, `cpp-tips.md`, `improving-the-code.md`, `tips.md`,
  `ij1-ij2-cheat-sheet.md`, `rois.md`, `kotlin.md`, `gradle.md`,
  `writing-ops.md`). `learn/` and the main `develop/` set were mined in pass 1.
- Possible pass-4 candidates in `develop/` (check existing questions first —
  several are likely already covered by pass-1/2 rows): `index.md`,
  `updaterv1.md`, `updaterv2.md`, `source.md`, `javadoc.md`, `wish-list.md`,
  `profiling.md`, `debian-notes.md`, `using-weka.md`, `ij1-unit-tests.md`,
  `debugging.md`, `debugging-exercises.md`, `maven.md`, `github.md`,
  `command-line.md`, `logging.md`.

### Op-name coverage (bucket 2, currently 222 rows)

323 files carry `@implNote op names=` in `sources/scijava/scijava-ops-image`.
Pass 1 covered filter (29), threshold (27), morphology/segmentation (~28).
Pass 2 covered the remaining categories at reduced depth: math
(`ops_math`+`ops_math_b`, 19 rows), transform (16), features (10),
create/geom (`ops_create_geom`, 12), stats (8), convert/logic
(`ops_convert_logic`, 8), imageMoments (7). Pass 3 attacked the **depth gap**
(+52 rows): `ops_depth` (11 — the 18 previously uncovered op files:
complexConjugateMultiply, shear/unshearView, the padInputFFT/padShiftKernel
families, create.labelingMapping, image.ascii, image.distanceTransform,
deconvolve firstGuess/normalizationFactor + richardsonLucyTV, topology
boxCount/eulerCharacteristic26N/26NFloating/eulerCorrection),
`ops_threshold_b` (5 — local methods + remaining global methods),
`ops_morph_b` (8 — Table2Ds, thinning, BlackTopHat vs topHat),
`ops_flimj` (10 — both FLIM generations), `imglib_algorithm` (18 — the
algorithm library behind the ops). Still thinner than the op-file counts:
stats (~8 rows vs 29 op files) and math (~19 vs 67) — a pass-4 deepening
would grep each op's javadoc and write "How do I X with SciJava Ops?" rows,
grouping 8–12 ops per row where they share a theme.

### Source repos not yet deeply mined

- **None left from the pass-2/3 backlog.** Mined in pass 3:
  `sources/imglib2-algorithm` (imglib_algorithm, 18 rows),
  `sources/flimj-ops` + `sources/scijava/scijava-ops-flim` (ops_flimj, 10
  rows), the legacy `sources/imagej-ops` tree — 35 namespaces + legacy-only
  internals (ops_framework_legacy, 10 rows) — plus the scijava-ops-image
  depth passes (ops_depth, ops_morph_b, ops_threshold_b) and the
  scijava-common service sweep (ops_framework_c).
- Mined in pass 2: `sources/scijava-common` + `sources/scijava` utilities
  (framework parts), `sources/scripting` (scripting_c), `sources/fiji/fiji`
  bin/pom structure (ecosystem_c), `sources/imglib2/imglib2` core concepts
  (framework parts).
- Pass-4 candidates if depth is wanted: the stats/math op-file tails in
  scijava-ops-image (see the op-name coverage note), `sources/pom-scijava`
  parent-POM internals, `sources/scijava-scripts` (the release tooling the
  beginner's-guide rows reference).

### Bucket growth — targets vs actuals (338 → 656 → 795 rows)

| bucket | pass 1 | target | pass 2 | result | pass 3 |
|---|---:|---:|---:|---|---:|
| 1 framework | 34 | 70 | 54 | short 16 | 81 |
| 2 ops | 90 | 220 | 170 | short 50 | 222 |
| 3 task-mapping | 48 | 110 | 110 | met | 110 |
| 4 ecosystem | 49 | 100 | 102 | met | 162 |
| 5 troubleshooting | 41 | 90 | 89 | met (~) | 89 |
| 6 scripting | 44 | 100 | 99 | met (~) | 99 |
| wiki | 32 | — | 32 | no target | 32 |

(Mining methods per bucket are recorded in "State after pass 2" and
"State after pass 3" above. Pass-3 bucket targets: framework ≥ 70 (the
pass-2 shortfall), ops depth +~50, ecosystem +60–95 from the 13-page wiki
backlog — all met: 81 / 222 (+52) / 162 (+60).)

## Housekeeping

- Row counts: use the Python snippet, **not `wc -l`** (files may lack trailing
  newlines; `wc -l` undercounts).
- Large parallel `read_file` batches truncate into
  `~/.qwen/tmp/<session>/tool-results/send-boundary-*.txt` artifacts — follow the
  exact path in the truncation notice; re-reads can produce second-level
  artifacts the same way.
- Git: the agent stages nothing and commits nothing — Edward's alone.
"""Assemble data/parts/*.jsonl into the three guide files and split 95/5."""

import json
import random
from collections import Counter

PARTS = {
    "data/scijava_ops.jsonl": [
        "ops_framework", "ops_filter", "ops_threshold", "ops_threshold_b",
        "ops_morph_segment", "ops_morph_b", "task_mapping",
        "scripting_a", "scripting_b",
        "ops_framework_b", "ops_framework_b2", "ops_framework_c",
        "ops_math", "ops_math_b", "ops_transform",
        "ops_features", "ops_create_geom", "ops_stats",
        "ops_convert_logic", "ops_imagemoments",
        "scripting_c", "task_mapping_b",
        "ops_flimj", "imglib_algorithm", "ops_framework_legacy", "ops_depth",
        "scriptgen_groovy", "scriptgen_jython", "scriptgen_bean",
        "scriptgen_macro", "scriptgen_python",
        "canonical_a", "canonical_b", "canonical_c",
    ],
    "data/fiji_ecosystem.jsonl": [
        "ecosystem_a", "ecosystem_b",
        "troubleshooting_a", "troubleshooting_b",
        "ecosystem_c", "troubleshooting_c",
        "ecosystem_d", "ecosystem_e", "ecosystem_f", "ecosystem_g",
    ],
    "data/wiki_qa.jsonl": [
        "wiki_qa_a", "wiki_qa_b",
    ],
}


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    # Stage parts into the three guide files.
    counts = {}
    for out, parts in PARTS.items():
        rows = []
        for name in parts:
            rows += load(f"data/parts/{name}.jsonl")
        with open(out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        counts[out] = len(rows)
        print(f"{out}: {len(rows)} rows ({', '.join(parts)})")

    # Sanity checks across everything.
    rows = []
    for out in PARTS:
        for r in load(out):
            msgs = r["messages"]
            assert msgs[0]["role"] == "user", msgs
            assert msgs[-1]["role"] == "assistant", msgs
            assert len(msgs) == 2, msgs
            assert msgs[0]["content"].strip() and msgs[-1]["content"].strip()
            rows.append(r)

    questions = Counter(
        " ".join(r["messages"][0]["content"].split()).lower() for r in rows
    )
    dups = [q for q, c in questions.items() if c > 1]
    assert not dups, dups

    # Shuffle and split 95/5 (no FineTome mix-in per decision).
    random.seed(3407)
    random.shuffle(rows)
    cut = int(len(rows) * 0.95)

    with open("data/train.jsonl", "w") as f:
        for r in rows[:cut]:
            f.write(json.dumps(r) + "\n")
    with open("data/eval.jsonl", "w") as f:
        for r in rows[cut:]:
            f.write(json.dumps(r) + "\n")

    print(f"\n{len(rows)} total rows; {cut} train / {len(rows) - cut} eval")


if __name__ == "__main__":
    main()
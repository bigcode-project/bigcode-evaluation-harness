"""Write canonical solutions as generations (sanity check of the scoring setup).

Each generation has exactly the shape run_agent.py saves: the runnable file
(language prefix + declaration + body) up to the test block, with the body
replaced by `canonical_solution`.
"""
import argparse
import json
from pathlib import Path

from datasets import load_dataset

import run_agent as ra

ap = argparse.ArgumentParser()
ap.add_argument("--output-dir", type=Path, required=True)
args = ap.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
tasks = json.loads((ra.HERE / "parity_sample.json").read_text())["tasks"]
for lang in ["js", "java", "go", "cpp", "rust"]:
    task = ra.create_task(lang, "fixtests")()
    ds = load_dataset("bigcode/humanevalpack", lang, split="test", revision=ra.DATASET_REVISION)
    for tid in [t for t in tasks if t.startswith(lang + "-")]:
        doc = dict(ds[int(tid.split("-")[1])])
        doc["buggy_solution"] = doc["canonical_solution"]
        program = ra.runnable_context(lang, task, doc)
        gen = program[: program.rfind(doc["test"].rstrip())]
        (args.output_dir / f"{tid}.generation.txt").write_text(gen, encoding="utf-8", newline="\n")
print("done")

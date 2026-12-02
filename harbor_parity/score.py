"""Score original-side parity generations with this harness' evaluator.

Each generation saved by run_agent.py is graded on its own through
`humanevalfixtests-<lang>`'s `process_results` (which applies the upstream
language pre-processing and calls the Muennighoff/code_eval_octopack
executor), so per-task pass/fail is available for the parity comparison.

Run inside the scoring image (see Dockerfile.eval):
    docker run --rm -v "$PWD/harbor_parity:/hp" humanevalpack-original-eval \
        python /hp/score.py --output-dir /hp/outputs/run1
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import time
from pathlib import Path

from datasets import DatasetDict, load_dataset

import bigcode_eval.tasks.humanevalpack as hep
from bigcode_eval.tasks.humanevalpack import create_task

# process_results calls evaluate.load("Muennighoff/code_eval_octopack") on every
# call; load the metric once since each problem is graded separately here.
_load, _metrics = hep.load, {}


def _cached_load(name, *args, **kwargs):
    if name not in _metrics:
        for attempt in range(5):  # the Hub download can be flaky
            try:
                _metrics[name] = _load(name, *args, **kwargs)
                break
            except FileNotFoundError:
                if attempt == 4:
                    raise
                time.sleep(10)
    return _metrics[name]


hep.load = _cached_load

DATASET_REVISION = "9a41762f73a8cb23bb5811b73d5aab164efcf378"
HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--sample", type=Path, default=HERE / "parity_sample.json")
    ap.add_argument("--tasks", nargs="*", help="subset of sample task ids (e.g. js-9)")
    args = ap.parse_args()
    os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    os.chdir(args.output_dir)  # the Rust executor builds in ./rust

    tasks = json.loads(args.sample.read_text())["tasks"]
    if args.tasks:
        tasks = [t for t in tasks if t in set(args.tasks)]
    results = {}
    for lang in ["js", "java", "go", "cpp", "rust"]:
        lang_tasks = [t for t in tasks if t.startswith(lang + "-")]
        if not lang_tasks:
            continue
        task = create_task(lang, "fixtests")()
        for attempt in range(5):  # the Hub can be flaky
            try:
                full = load_dataset("bigcode/humanevalpack", lang, split="test", revision=DATASET_REVISION)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(15)
        for tid in lang_tasks:
            n = int(tid.split("-")[1])
            gen_file = args.output_dir / f"{tid}.generation.txt"
            generation = gen_file.read_text(encoding="utf-8") if gen_file.exists() else ""
            # Grade this one problem: process_results walks get_dataset() in order
            task.dataset = DatasetDict({"test": full.select([n])})
            ref = task.get_reference(task.get_dataset()[0])
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                metrics = task.process_results([[generation]], [ref])
            passed = float(metrics["pass@1"]) == 1.0
            results[tid] = int(passed)
            print(f"{tid}: {'pass' if passed else 'fail'}", flush=True)

    summary = {
        "n_tasks": len(results),
        "n_passed": sum(results.values()),
        "accuracy": sum(results.values()) / len(results) if results else 0.0,
        "per_task": results,
    }
    (args.output_dir / "scores.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}))


if __name__ == "__main__":
    main()

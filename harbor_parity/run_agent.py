"""Original-side parity runner for HumanEvalFixTests (Harbor parity, Scenario 2).

OctoPack evaluates single-shot generations and has no agent harness. For
parity with the Harbor adapter, the same agent (mini-swe-agent, same version,
model and settings as Harbor's built-in `mini-swe-agent` agent) is run here on
problems loaded through this harness' own `humanevalfixtests-<lang>` task:

* the instruction is the HumanEvalFix instruction from
  `HumanEvalFixBase.get_prompt` ("Fix bugs in <entry_point>."), followed by
  the same agent instructions the Harbor tasks use;
* the agent edits one file holding the HumanEvalFixTests context
  (`get_prompt_base(doc) + buggy_solution + "\\n" + test`) with the language
  prefix the evaluator adds before execution, so that it can be run;
* the edited code before the (unchanged) test block is saved as the
  generation, which `score.py` grades with this harness' `process_results`.

Usage (from the repository root, with OPENAI_API_KEY and OPENAI_BASE_URL set):
    python harbor_parity/run_agent.py --output-dir harbor_parity/outputs/run1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from datasets import load_dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def _load_humanevalpack():
    """Import bigcode_eval/tasks/humanevalpack.py by path.

    Importing it through the `bigcode_eval.tasks` package would import every
    task module, some of which need Linux-only modules (e.g. fcntl); this
    runner also has to work on the Docker host.
    """
    import importlib.util

    path = HERE.parent / "bigcode_eval" / "tasks" / "humanevalpack.py"
    spec = importlib.util.spec_from_file_location("humanevalpack_task", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_hep = _load_humanevalpack()
IMPORT_HELPER, create_task = _hep.IMPORT_HELPER, _hep.create_task

DATASET_REVISION = "9a41762f73a8cb23bb5811b73d5aab164efcf378"
LANG_FILE = {
    "js": "/workspace/solution.js",
    "java": "/workspace/Main.java",
    "go": "/workspace/main_test.go",
    "cpp": "/workspace/solution.cpp",
    "rust": "/workspace/src/main.rs",
}
LANG_RUN = {
    "js": "node /workspace/solution.js",
    "java": "cd /workspace && javac Main.java && java -cp . Main",
    "go": "cd /workspace && go test main_test.go",
    "cpp": "cd /workspace && g++ -std=c++11 solution.cpp -lcrypto -lssl && ./a.out",
    "rust": "cd /workspace && cargo test",
}
RUST_CARGO_TOML = """[package]
name = "rust"
version = "0.1.0"
edition = "2021"

[dependencies]
rand = "0.4"
regex = "1"
md5 = "0.7.0"
"""
EXTRA_NOTES = {
    "js": "\nThe program must not print anything when it is run: any output on stdout or stderr (including failed `console.assert` calls) counts as a failure.\n",
}
AGENT_TEMPLATE = """{instruction}

Please fix the function in {file_path} such that all test cases pass.
Environment has been set up for you to start working. You may assume all necessary tools are installed.
You can run the tests with:

```
{run_command}
```
{extra_notes}
# Problem Statement
{problem_statement}

IMPORTANT: You should ONLY interact with the environment provided to you AND NEVER ASK FOR HUMAN HELP.
You should NOT modify the existing test code at the end of {file_path}; it is re-run unchanged by the grader. If needed, you can add new test cases in a NEW file to reproduce the issue.
You SHOULD INCLUDE PROPER INDENTATION in your edit commands."""


def runnable_context(lang: str, task, doc: dict) -> str:
    """HumanEvalFixTests context with the evaluator's language prefix."""
    context = task.get_prompt_base(doc) + doc["buggy_solution"]  # rust: has fn main(){}
    test = doc["test"]
    if lang == "cpp":
        helpers = [h for h in IMPORT_HELPER["cpp"] if h.startswith("#include")]
        return "\n".join(helpers) + "\nusing namespace std;\n" + context + "\n" + test
    if lang == "go":
        imports = re.findall(r'"([^"]+)"', doc["test_setup"])
        code_lines = [
            ln for ln in (context + "\n" + test).split("\n") if not ln.strip().startswith("//")
        ]
        for pkg in IMPORT_HELPER["go"]:
            ident = pkg.split("/")[-1]
            pat = re.compile(r"(?<![\w.])" + re.escape(ident) + r"\.")
            if pkg not in imports and any(pat.search(ln) for ln in code_lines):
                imports.append(pkg)
        header = "package main\n\nimport (\n" + "".join(f'    "{p}"\n' for p in imports) + ")\n"
        return header + context + "\n" + test
    return context + "\n" + test


def build_instruction(lang: str, task, doc: dict, program: str) -> str:
    # HumanEvalFixBase.get_prompt uses exactly this instruction
    instruction = f'Fix bugs in {doc["entry_point"]}.'
    fence = "```"
    return AGENT_TEMPLATE.format(
        instruction=instruction,
        file_path=LANG_FILE[lang],
        run_command=LANG_RUN[lang],
        extra_notes=EXTRA_NOTES.get(lang, ""),
        problem_statement=f"{fence}{lang}\n{program.rstrip()}\n{fence}",
    )


def locate_test_block(content: str, block: str) -> int:
    """Index in ``content`` where the upstream test block starts, or -1.

    Identical to ``locate_test_block`` in the adapter's tests/verify.py: exact
    match first, then a whitespace-insensitive match, since agents often run a
    formatter (e.g. ``gofmt``) over the whole file. Only the candidate boundary
    is taken from the edited file; scoring always uses the pristine tests.
    """
    idx = content.rfind(block.rstrip())
    if idx != -1:
        return idx
    target = "".join(block.split())
    if not target:
        return -1
    positions = [i for i, c in enumerate(content) if not c.isspace()]
    squashed = "".join(content[i] for i in positions)
    j = squashed.rfind(target)
    return positions[j] if j != -1 else -1


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)


def build_images(langs: list[str], version: str) -> None:
    for lang in langs:
        with tempfile.TemporaryDirectory() as ctx:
            ws = Path(ctx) / "workspace"
            ws.mkdir()
            if lang == "rust":
                (ws / "Cargo.toml").write_text(RUST_CARGO_TOML, newline="\n")
            r = sh(["docker", "build", "-q", "-t", f"hep-agent-base-{lang}",
                    "-f", str(HERE / "agent_images" / f"{lang}.Dockerfile"), ctx])
            if r.returncode:
                raise SystemExit(f"build base {lang} failed:\n{r.stderr[-3000:]}")
        r = sh(["docker", "build", "-q", "-t", f"hep-agent-{lang}",
                "--build-arg", f"BASE=hep-agent-base-{lang}",
                "--build-arg", f"MSWEA_VERSION={version}",
                "-f", str(HERE / "agent_images" / "mswea.Dockerfile"), str(HERE / "agent_images")])
        if r.returncode:
            raise SystemExit(f"build agent {lang} failed:\n{r.stderr[-3000:]}")
        print(f"built hep-agent-{lang}", flush=True)


def run_one(item: dict, args, out_dir: Path) -> dict:
    tid, lang = item["task"], item["lang"]
    gen_path = out_dir / f"{tid}.generation.txt"
    if gen_path.exists() and not args.overwrite:
        return {"task": tid, "skipped": True}
    name = f"hep-parity-{tid}-{os.getpid()}-{int(time.time())}"
    t0 = time.time()
    rec = {"task": tid, "source_task_id": item["source_task_id"]}
    try:
        r = sh(["docker", "run", "-d", "--name", name, f"hep-agent-{lang}", "sleep", "infinity"])
        if r.returncode:
            raise RuntimeError(r.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "file").write_text(item["program"], encoding="utf-8", newline="\n")
            (tmp / "instruction.md").write_text(item["instruction"], encoding="utf-8", newline="\n")
            target = LANG_FILE[lang]
            sh(["docker", "exec", name, "mkdir", "-p", str(Path(target).parent).replace("\\", "/")])
            sh(["docker", "cp", str(tmp / "file"), f"{name}:{target}"])
            sh(["docker", "cp", str(tmp / "instruction.md"), f"{name}:/tmp/instruction.md"])
            if lang == "rust":
                (tmp / "Cargo.toml").write_text(RUST_CARGO_TOML, newline="\n")
                sh(["docker", "cp", str(tmp / "Cargo.toml"), f"{name}:/workspace/Cargo.toml"])

            agent_cmd = (
                "mini-swe-agent --yolo "
                f"--model={shlex.quote(args.model)} "
                '--task="$(cat /tmp/instruction.md)" '
                "--output=/logs/agent/mini-swe-agent.trajectory.json "
                "-c mini "
                "-c model.model_kwargs.timeout=3600 "
                "-c model.model_kwargs.drop_params=true "
                f"-c model.model_kwargs.api_base={shlex.quote(os.environ['OPENAI_BASE_URL'])} "
                "--exit-immediately 2>&1 </dev/null | tee /logs/agent/mini-swe-agent.txt"
            )
            try:
                r = subprocess.run(
                    ["docker", "exec",
                     "-e", "MSWEA_CONFIGURED=true",
                     "-e", "MSWEA_COST_TRACKING=ignore_errors",
                     "-e", "OPENAI_API_KEY",
                     name, "bash", "-c", agent_cmd],
                    capture_output=True, timeout=args.agent_timeout,
                    env=os.environ,
                )
                rec["agent_exit_code"] = r.returncode
            except subprocess.TimeoutExpired:
                rec["agent_timed_out"] = True

            sh(["docker", "cp", f"{name}:{target}", str(tmp / "edited")])
            sh(["docker", "cp", f"{name}:/logs/agent/mini-swe-agent.trajectory.json",
                str(out_dir / f"{tid}.trajectory.json")])
            edited = (tmp / "edited").read_text(encoding="utf-8", errors="replace") \
                if (tmp / "edited").exists() else ""
        edited = edited.replace("\r\n", "\n")
        (out_dir / f"{tid}.final.txt").write_text(edited, encoding="utf-8", newline="\n")
        idx = locate_test_block(edited, item["test"])
        if idx == -1:
            rec["test_block_modified"] = True
            generation = ""  # same rule as the Harbor verifier: tampered tests fail
        else:
            generation = edited[:idx]
        gen_path.write_text(generation, encoding="utf-8", newline="\n")
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)
    finally:
        sh(["docker", "rm", "-f", name])
    rec["duration_sec"] = round(time.time() - t0, 1)
    (out_dir / f"{tid}.meta.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--sample", type=Path, default=HERE / "parity_sample.json")
    ap.add_argument("--tasks", nargs="*", help="subset of sample task ids (e.g. js-9)")
    ap.add_argument("--model", default="openai/deepseek-v4.1-flash")
    ap.add_argument("--mswea-version", default="2.4.6")
    ap.add_argument("--agent-timeout", type=int, default=600)
    ap.add_argument("-n", "--concurrency", type=int, default=8)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    for var in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
        if not os.environ.get(var):
            raise SystemExit(f"{var} is not set")

    tasks = json.loads(args.sample.read_text())["tasks"]
    if args.tasks:
        tasks = [t for t in tasks if t in set(args.tasks)]
    langs = sorted({t.split("-")[0] for t in tasks})
    if not args.skip_build:
        build_images(langs, args.mswea_version)

    items = []
    for lang in langs:
        task = create_task(lang, "fixtests")()
        ds = load_dataset("bigcode/humanevalpack", lang, split="test", revision=DATASET_REVISION)
        for tid in tasks:
            if not tid.startswith(lang + "-"):
                continue
            n = int(tid.split("-")[1])
            doc = ds[n]
            assert doc["task_id"].split("/")[1] == str(n), doc["task_id"]
            program = runnable_context(lang, task, doc)
            items.append({
                "task": tid, "lang": lang, "source_task_id": doc["task_id"],
                "program": program, "test": doc["test"],
                "instruction": build_instruction(lang, task, doc, program),
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(lambda it: run_one(it, args, args.output_dir), items))


if __name__ == "__main__":
    main()

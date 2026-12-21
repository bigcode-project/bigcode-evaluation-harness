# HumanEvalFix parity for the Harbor `humanevalpack` adapter

Original-side code for the parity experiment of the Harbor `humanevalpack`
adapter (https://github.com/harbor-framework/adapters/pull/142).

This harness only does single-shot generation, so parity uses Harbor's
Scenario 2: the same agent (mini-swe-agent 2.4.6) runs on both sides, and this
side is scored with this repository's own evaluator
(`HumanEvalFixTests.process_results` -> `Muennighoff/code_eval_octopack`).

- `parity_sample.json` - the 80 sampled tasks (16 per language).
- `agent_images/` - per-language images (same Dockerfiles as the adapter) plus
  mini-swe-agent, installed the way Harbor installs it.
- `run_agent.py` - builds each task's runnable file and instruction with the
  same rules as the adapter, runs the agent in a container, and saves
  everything before the upstream test block as the generation.
- `Dockerfile.eval` - every HumanEvalPack toolchain plus this repository.
- `score.py` - grades each generation through `process_results` (one problem
  at a time) and writes `scores.json`.
- `make_oracle_generations.py` - canonical-solution generations, used to check
  the scorer (80/80 pass).

```bash
docker build -f harbor_parity/Dockerfile.eval -t humanevalpack-original-eval .
export OPENAI_API_KEY=... OPENAI_BASE_URL=...
uv run --python 3.11 --with datasets --with evaluate python harbor_parity/run_agent.py \
    --output-dir harbor_parity/outputs/run1 --model openai/deepseek-v4.1-flash -n 2
docker run --rm -v "$PWD/harbor_parity:/hp" humanevalpack-original-eval \
    python /hp/score.py --output-dir /hp/outputs/run1
```

Original-side pass@1 was 98.75%, 98.75%, and 100.00% across the three
[80-task runs](https://huggingface.co/datasets/Mingqwq111/humanevalpack-parity-experiments/tree/5218fb12c8bc034d3fb6c39e4ee08f42ef4a6920/adapters/humanevalpack/results_collection)
(99.17% ± 0.42 percentage points, mean ± sample SEM).

In run 2, an endpoint connection error prevented any model response for
`java-119`. The December 16, 2026 rerun passed, bringing the count from
78/80 to 79/80. The [original-side archive](https://huggingface.co/datasets/Mingqwq111/humanevalpack-parity-experiments/tree/5218fb12c8bc034d3fb6c39e4ee08f42ef4a6920/adapters/humanevalpack/original_parity)
keeps the first attempt in `discarded/run2-java119-attempt1/`.

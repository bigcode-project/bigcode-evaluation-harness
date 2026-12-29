"""Resume-from-intermediate alignment tests for Evaluator.generate_text.

The heavy generation stack (torch/transformers via bigcode_eval.generation
and the task registry) is stubbed out: these tests only exercise how
intermediate generations are combined with newly generated ones.
"""

import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

_calls = []


class _FakeTask:
    def get_dataset(self):
        return ["d0", "d1", "d2"]

    def get_reference(self, doc):
        return f"ref-{doc}"


def _fake_parallel_generations(
    task,
    dataset,
    accelerator,
    model,
    tokenizer,
    n_tasks,
    args,
    curr_sample_idx=0,
    intermediate_generations=None,
    **kwargs,
):
    _calls.append((n_tasks, curr_sample_idx))
    return (intermediate_generations or []) + [
        [f"gen-for-task-{curr_sample_idx + i}"] for i in range(n_tasks)
    ]


def _install_stubs():
    pkg = types.ModuleType("bigcode_eval")
    pkg.__path__ = [str(REPO_ROOT / "bigcode_eval")]
    tasks = types.ModuleType("bigcode_eval.tasks")
    tasks.get_task = lambda name, args: _FakeTask()
    generation = types.ModuleType("bigcode_eval.generation")
    generation.parallel_generations = _fake_parallel_generations
    pkg.tasks = tasks
    sys.modules.setdefault("bigcode_eval", pkg)
    sys.modules["bigcode_eval.tasks"] = tasks
    sys.modules["bigcode_eval.generation"] = generation


_install_stubs()

from bigcode_eval.evaluator import Evaluator  # noqa: E402


def _make_evaluator():
    args = types.SimpleNamespace(
        metric_output_path=None,
        allow_code_execution=False,
        limit=None,
        limit_start=0,
        check_references=False,
        save_generations_path="out.json",
        save_every_k_tasks=-1,
        n_samples=1,
    )
    return Evaluator(types.SimpleNamespace(is_main_process=True), None, None, args)


class TestIntermediateResume(unittest.TestCase):
    def setUp(self):
        _calls.clear()
        self.evaluator = _make_evaluator()

    def test_completed_prefix_resumes_at_next_task(self):
        generations, references = self.evaluator.generate_text(
            "fake", intermediate_generations=[["gen-for-task-0"], [], []]
        )
        self.assertEqual(
            generations,
            [["gen-for-task-0"], ["gen-for-task-1"], ["gen-for-task-2"]],
        )
        self.assertEqual(references, ["ref-d0", "ref-d1", "ref-d2"])
        self.assertEqual(_calls, [(2, 1)])

    def test_hole_in_intermediate_is_rejected(self):
        # Task 1 is empty but task 2 is completed. Filtering the empty entry
        # would score gen-for-task-2 against ref-d1.
        with self.assertRaises(ValueError):
            self.evaluator.generate_text(
                "fake",
                intermediate_generations=[["gen-for-task-0"], [], ["gen-for-task-2"]],
            )
        self.assertEqual(_calls, [])

    def test_more_completed_than_tasks_is_rejected(self):
        with self.assertRaises(ValueError):
            self.evaluator.generate_text(
                "fake", intermediate_generations=[["a"], ["b"], ["c"], ["d"]]
            )
        self.assertEqual(_calls, [])

    def test_all_completed_skips_generation(self):
        generations, references = self.evaluator.generate_text(
            "fake", intermediate_generations=[["a"], ["b"], ["c"]]
        )
        self.assertEqual(generations, [["a"], ["b"], ["c"]])
        self.assertEqual(references, ["ref-d0", "ref-d1", "ref-d2"])
        self.assertEqual(_calls, [])


if __name__ == "__main__":
    unittest.main()

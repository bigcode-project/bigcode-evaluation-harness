# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bigcode_eval.evaluator import Evaluator
from bigcode_eval.tasks.santacoder_fim import SantaCoderFIM, StarCoderFIM


class FIMLanguageTests(unittest.TestCase):
    def setUp(self):
        rows = [
            {"language": lang, "canonical_solution": lang}
            for lang in ("py", "js", "java")
        ]
        loader = patch("bigcode_eval.base.load_dataset", return_value={"train": rows})
        loader.start()
        self.addCleanup(loader.stop)

    def evaluate_slice(self, task):
        args = SimpleNamespace(
            limit_start=1,
            limit=2,
            check_references=True,
            metric_output_path=None,
            allow_code_execution=False,
            load_generations_path=None,
            save_generations_path="unused.json",
            save_references=False,
            save_generations=False,
        )
        evaluator = Evaluator(SimpleNamespace(is_main_process=True), None, None, args)
        with patch("bigcode_eval.evaluator.tasks.get_task", return_value=task):
            with patch.dict(os.environ):
                return evaluator.evaluate("test_task")

    def test_reference_check_uses_languages_in_slice(self):
        for cls in (SantaCoderFIM, StarCoderFIM):
            with self.subTest(task=cls.__name__):
                self.assertEqual(
                    self.evaluate_slice(cls()),
                    {"py Exact Match": 0, "js Exact Match": 1, "java Exact Match": 1},
                )

    def test_default_offset_counts_all_candidates(self):
        scores = SantaCoderFIM().process_results([["py", "other"]], ["py"])
        self.assertEqual(scores["py Exact Match"], 0.5)

    def test_two_argument_metric_still_works(self):
        task = SantaCoderFIM()
        task.process_results = lambda generations, references: references
        self.assertEqual(self.evaluate_slice(task), ["js", "java"])

# SPDX-License-Identifier: Apache-2.0

import os
import unittest
from unittest.mock import patch

from bigcode_eval.tasks.custom_metrics import code_eval


@patch.dict(os.environ, {"HF_ALLOW_CODE_EVAL": "1"})
@patch.object(code_eval, "check_correctness")
class CodeEvalTest(unittest.TestCase):
    def test_incomplete_batches_are_rejected_before_execution(self, check):
        check.return_value = {"task_id": 0, "completion_id": 0, "passed": True}
        for predictions, references in [
            ([["one"]], ["test", "test"]),
            ([["one"], ["two"]], ["test"]),
            ([["one"], []], ["test", "test"]),
            ([], []),
        ]:
            with self.subTest(predictions=predictions, references=references):
                with self.assertRaises(ValueError):
                    code_eval.compute_code_eval(predictions, references)
                check.assert_not_called()

    def test_pass_at_one_weights_tasks_equally(self, check):
        def fake_check(program, timeout, task_id, completion_id):
            return {
                "task_id": task_id,
                "completion_id": completion_id,
                "passed": task_id == 0,
            }

        check.side_effect = fake_check
        scores, _ = code_eval.compute_code_eval(
            [["one", "two"], ["three"]], ["test", "test"], k=[1, 2]
        )
        self.assertEqual(scores, {"pass@1": 0.5})

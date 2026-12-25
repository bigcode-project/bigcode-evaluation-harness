# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest

from bigcode_eval.generation import parallel_generations


@pytest.mark.parametrize("indices", [[0, 1, 2, 3, 4], [2, 3]])
def test_load_generations_with_offset(tmp_path, indices):
    path = tmp_path / "generations.json"
    path.write_text(json.dumps([[str(i)] for i in indices]))
    args = SimpleNamespace(load_generations_path=path, limit_start=2)
    accelerator = SimpleNamespace(is_main_process=True)
    actual = parallel_generations(None, range(5), accelerator, None, None, 2, args)
    assert actual == [["2"], ["3"]]

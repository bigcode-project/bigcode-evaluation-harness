# SPDX-License-Identifier: Apache-2.0
import sys

import pytest

from bigcode_eval.tasks import get_task
from main import parse_args


@pytest.fixture
def doc(monkeypatch):
    example = {"prompt": "left", "suffix": "right"}
    monkeypatch.setattr("bigcode_eval.base.load_dataset", lambda **kwargs: {"train": [example]})
    return example


@pytest.mark.parametrize(
    "name,prompt,stops",
    [
        (
            "santacoder_fim",
            "<fim-prefix>left<fim-suffix>right<fim-middle>",
            ["<|endoftext|>", "<|filename|>"],
        ),
        (
            "starcoder_fim",
            "<fim_prefix>left<fim_suffix>right<fim_middle>",
            ["<|endoftext|>", "<|filename|>", "<file_sep>"],
        ),
    ],
)
def test_default_fim_tokens(name, prompt, stops, doc):
    task = get_task(name)
    assert task.get_prompt(doc) == prompt
    assert task.stop_words == stops
    task.stop_words.append("extra")
    assert get_task(name).stop_words == stops


@pytest.mark.parametrize("name", ["santacoder_fim", "starcoder_fim"])
def test_custom_fim_tokens(name, doc, monkeypatch):
    argv = [
        "main.py", "--tasks", name,
        "--fim_tokens", "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>",
        "--stop_words", "<stop>", "<end>",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    args = parse_args()
    task = get_task(name, args)
    prompt = "<|fim_prefix|>left<|fim_suffix|>right<|fim_middle|>"
    assert task.get_prompt(doc) == prompt
    assert task.stop_words == ["<stop>", "<end>"]
    assert task.postprocess_generation(prompt + "fill<end>extra<stop>", 0) == "fill"
    task.stop_words.append("eos")
    assert args.stop_words == ["<stop>", "<end>"]
    assert "<stop>" not in get_task("humaneval", args).stop_words

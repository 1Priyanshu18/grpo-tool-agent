import inspect

import pytest
from transformers.utils import get_json_schema

from grpo_tool_agent.smoke import ToyTodoEnv, build_toy_dataset


def make_env(existing="milk", to_add="bread"):
    env = ToyTodoEnv()
    env.reset(existing=existing, to_add=to_add)
    return env


def test_correct_solution_scores_one():
    env = make_env()
    env.complete_todo(1)
    env.add_todo("Bread")
    assert env.get_reward() == 1.0


def test_partial_or_extra_work_scores_zero():
    only_added = make_env()
    only_added.add_todo("bread")
    added_twice = make_env()
    added_twice.complete_todo(1)
    added_twice.add_todo("bread")
    added_twice.add_todo("bread")
    assert only_added.get_reward() == 0.0
    assert added_twice.get_reward() == 0.0


def test_missing_id_raises_with_message_for_the_model():
    with pytest.raises(ValueError, match="Existing ids: \\[1\\]"):
        make_env().complete_todo(7)


def test_every_public_method_is_a_valid_tool():
    # TRL exposes every public method except reset and get_reward as a tool.
    names = [
        name
        for name, _ in inspect.getmembers(ToyTodoEnv, inspect.isfunction)
        if not name.startswith("_") and name not in ("reset", "get_reward")
    ]
    assert names == ["add_todo", "complete_todo"]
    schema = get_json_schema(ToyTodoEnv.complete_todo)
    assert schema["function"]["parameters"]["properties"]["todo_id"]["type"] == "integer"
    get_json_schema(ToyTodoEnv.add_todo)


def test_dataset_is_seeded_and_feeds_reset():
    first = build_toy_dataset(8, seed=0)
    assert first.to_list() == build_toy_dataset(8, seed=0).to_list()
    row = first[0]
    env = ToyTodoEnv()
    env.reset(**{k: v for k, v in row.items() if k != "prompt"})
    assert env.target_done == row["existing"]

import pytest
from transformers.utils import get_json_schema

from grpo_tool_agent.smoke import ToyTodoEnv, build_toy_dataset, toy_reward


def make_env(existing="milk", to_add="bread"):
    env = ToyTodoEnv()
    env.reset(existing=existing, to_add=to_add)
    return env


def test_correct_solution_scores_one():
    env = make_env()
    env.complete_todo(1)
    env.add_todo("Bread")
    assert toy_reward([env]) == [1.0]


def test_partial_or_extra_work_scores_zero():
    only_added = make_env()
    only_added.add_todo("bread")
    added_twice = make_env()
    added_twice.complete_todo(1)
    added_twice.add_todo("bread")
    added_twice.add_todo("bread")
    assert toy_reward([only_added, added_twice]) == [0.0, 0.0]


def test_missing_id_raises_with_message_for_the_model():
    with pytest.raises(ValueError, match="Existing ids: \\[1\\]"):
        make_env().complete_todo(7)


def test_tools_produce_schemas():
    env = make_env()
    schema = get_json_schema(env.complete_todo)
    assert schema["function"]["parameters"]["properties"]["todo_id"]["type"] == "integer"
    get_json_schema(env.add_todo)


def test_dataset_is_seeded_and_feeds_reset():
    first = build_toy_dataset(8, seed=0)
    assert first.to_list() == build_toy_dataset(8, seed=0).to_list()
    row = first[0]
    env = ToyTodoEnv()
    env.reset(**{k: v for k, v in row.items() if k != "prompt"})
    assert env.target_done == row["existing"]

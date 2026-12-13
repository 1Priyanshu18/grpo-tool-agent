import pytest
from transformers import AutoTokenizer

from grpo_tool_agent.tasks import make_task
from grpo_tool_agent.traces import run_attempts, summarize


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")


def tool_call(name, **args):
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call><|im_end|>"


def scripted(tokenizer, turns):
    """A fake teacher that gives the same scripted outputs to every task, turn by turn."""
    calls = iter(turns)

    def generate(prompts):
        text = next(calls)
        return [tokenizer.encode(text, add_special_tokens=False) for _ in prompts]

    return generate


def test_good_attempt_passes_and_keeps_no_thinking(tokenizer):
    title = make_task("add_todo", 0)[1]["title"]
    generate = scripted(
        tokenizer,
        [
            f"I'll add it.\n</think>\n\n{tool_call('add_todo', title=title)}",
            "I should confirm.\n</think>\n\nDone, it's on your list.<|im_end|>",
        ],
    )
    [record] = run_attempts(generate, tokenizer, [("add_todo", 0)], thinking=True)
    assert record["passed"] and record["turns"] == 2
    assert [m["role"] for m in record["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert record["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"title": title}
    assert all("reasoning_content" not in m for m in record["messages"])
    assert record["messages"][-1]["content"].strip() == "Done, it's on your list."


def test_bad_tool_and_endless_calls_fail(tokenizer):
    generate = scripted(tokenizer, [tool_call("add_task", title="x")] * 3)
    records = run_attempts(generate, tokenizer, [("add_todo", 0), ("add_todo", 1)], False, 3)
    assert not any(r["passed"] or r["finished"] for r in records)
    assert all(r["unknown_tools"] == 3 for r in records)
    assert "No tool called add_task" in records[0]["messages"][2]["content"]
    assert summarize(records)[0] == {
        "level": 1,
        "tasks": 2,
        "passed": 0,
        "pass_rate": 0.0,
        "mean_tokens": records[0]["tokens"],
    }

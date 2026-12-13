import copy

from trl.chat_template_utils import add_response_schema, parse_response

from grpo_tool_agent.env import WorkspaceEnv
from grpo_tool_agent.tasks import check_task, make_task


def env_tools(env):
    return [
        getattr(env, name)
        for name in dir(type(env))
        if not name.startswith("_") and name not in ("reset", "get_reward")
    ]


def call_tool(tools, call):
    name = call["function"]["name"]
    if name not in tools:
        return {"role": "tool", "name": name, "content": str({"error": f"No tool called {name}."})}
    try:
        result = tools[name](**call["function"]["arguments"])
    except Exception as e:
        result = {"error": str(e)}
    return {"role": "tool", "name": name, "content": str(result)}


def run_attempts(generate, tokenizer, tasks, thinking, max_turns=10, max_prompt_tokens=12000):
    """Play each (template, seed) task to a final reply; generate maps prompt ids to output ids."""
    tokenizer = add_response_schema(tokenizer)
    attempts = []
    for template, seed in tasks:
        world, task = make_task(template, seed)
        env = WorkspaceEnv()
        env.world = world
        attempts.append(
            {
                "task": task,
                "env": env,
                "start": copy.deepcopy(world),
                "messages": [{"role": "user", "content": task["prompt"]}],
                "reply": None,
                "tokens": 0,
                "unknown_tools": 0,
            }
        )
    running = attempts
    for _ in range(max_turns):
        batch = []
        for a in running:
            prompt = tokenizer.apply_chat_template(
                a["messages"],
                tools=env_tools(a["env"]),
                add_generation_prompt=True,
                enable_thinking=thinking,
                return_dict=False,
            )
            if len(prompt) <= max_prompt_tokens:
                batch.append((a, prompt))
        if not batch:
            break
        running = []
        outputs = generate([prompt for _, prompt in batch])
        for (a, prompt), ids in zip(batch, outputs, strict=True):
            a["tokens"] += len(ids)
            tools = {tool.__name__: tool for tool in env_tools(a["env"])}
            message = parse_response(tokenizer, ids, prefix=prompt, tools=list(tools.values()))
            a["messages"].append(message)
            if not message.get("tool_calls"):
                a["reply"] = message.get("content", "")
                continue
            for call in message["tool_calls"]:
                a["unknown_tools"] += call["function"]["name"] not in tools
                a["messages"].append(call_tool(tools, call))
            running.append(a)
    return [grade_attempt(a, thinking) for a in attempts]


def grade_attempt(attempt, thinking):
    task = attempt["task"]
    reply = attempt["reply"] or ""
    messages = [
        {k: v for k, v in m.items() if k != "reasoning_content"} for m in attempt["messages"]
    ]
    return {
        "template": task["template"],
        "seed": task["seed"],
        "level": task["level"],
        "thinking": thinking,
        "passed": attempt["reply"] is not None
        and check_task(task, attempt["start"], attempt["env"].world, reply),
        "finished": attempt["reply"] is not None,
        "turns": sum(m["role"] == "assistant" for m in messages),
        "tokens": attempt["tokens"],
        "unknown_tools": attempt["unknown_tools"],
        "messages": messages,
    }


def summarize(records):
    """Pass rate per level, plus mean generated tokens per task."""
    rows = []
    for level in (1, 2, 3, 4, "all"):
        chosen = [r for r in records if level == "all" or r["level"] == level]
        if not chosen:
            continue
        rows.append(
            {
                "level": level,
                "tasks": len(chosen),
                "passed": sum(r["passed"] for r in chosen),
                "pass_rate": round(sum(r["passed"] for r in chosen) / len(chosen), 3),
                "mean_tokens": round(sum(r["tokens"] for r in chosen) / len(chosen)),
            }
        )
    return rows

import random

import yaml
from datasets import Dataset

from grpo_tool_agent.runs import start_run

ITEMS = ["milk", "bread", "eggs", "rice", "tea", "soap", "batteries", "onions", "lentils", "paneer"]


class ToyTodoEnv:
    """Two-tool to-do list used only to check that the TRL tool loop runs end to end."""

    def reset(self, **kwargs) -> None:
        self.todos = {1: {"title": kwargs["existing"], "done": False}}
        self.target_add = kwargs["to_add"]
        self.target_done = kwargs["existing"]

    def add_todo(self, title: str) -> str:
        """
        Add an item to the to-do list.

        Args:
            title: The text of the to-do item.

        Returns:
            A confirmation with the new item's id.
        """
        todo_id = max(self.todos) + 1
        self.todos[todo_id] = {"title": title, "done": False}
        return f"Added to-do {todo_id}: {title}"

    def complete_todo(self, todo_id: int) -> str:
        """
        Mark a to-do item as done.

        Args:
            todo_id: The id of the item to complete.

        Returns:
            A confirmation message.
        """
        if todo_id not in self.todos:
            raise ValueError(f"No to-do with id {todo_id}. Existing ids: {sorted(self.todos)}")
        self.todos[todo_id]["done"] = True
        return f"Completed to-do {todo_id}"

    def is_solved(self) -> bool:
        titles = [t["title"].strip().lower() for t in self.todos.values()]
        done = [t["title"] for t in self.todos.values() if t["done"]]
        return titles.count(self.target_add) == 1 and done == [self.target_done]


def toy_reward(environments, **kwargs) -> list[float]:
    return [1.0 if env.is_solved() else 0.0 for env in environments]


def build_toy_dataset(n: int, seed: int) -> Dataset:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        existing, to_add = rng.sample(ITEMS, 2)
        request = (
            f"My to-do list has one item, '{existing}', with id 1. "
            f"Mark '{existing}' as done and add '{to_add}' to the list."
        )
        rows.append(
            {
                "prompt": [{"role": "user", "content": request}],
                "existing": existing,
                "to_add": to_add,
            }
        )
    return Dataset.from_list(rows)


def run_smoke(config: dict) -> None:
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    run_dir = start_run("smoke", config)
    args = GRPOConfig(
        output_dir=str(run_dir),
        seed=config["seed"],
        max_steps=config["max_steps"],
        learning_rate=config["learning_rate"],
        per_device_train_batch_size=config["num_generations"],
        num_generations=config["num_generations"],
        max_completion_length=config["max_completion_length"],
        max_tool_calling_iterations=config["max_tool_calling_iterations"],
        beta=0.0,
        fp16=True,
        bf16=False,
        model_init_kwargs={"dtype": "float16"},
        chat_template_kwargs={"enable_thinking": False},
        use_vllm=True,
        vllm_mode=config["vllm_mode"],
        vllm_gpu_memory_utilization=config["vllm_gpu_memory_utilization"],
        logging_steps=1,
        log_completions=True,
        save_strategy="no",
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=config["model"],
        args=args,
        train_dataset=build_toy_dataset(config["num_prompts"], config["seed"]),
        reward_funcs=toy_reward,
        environment_factory=ToyTodoEnv,
        peft_config=LoraConfig(
            r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"
        ),
    )
    trainer.train()
    (run_dir / "log_history.yaml").write_text(yaml.safe_dump(trainer.state.log_history))
    print(f"Smoke run finished, logs in {run_dir}")

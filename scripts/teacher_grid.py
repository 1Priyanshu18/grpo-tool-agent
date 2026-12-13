import argparse
import csv
import json

import yaml
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from grpo_tool_agent.runs import start_run
from grpo_tool_agent.tasks import read_manifest
from grpo_tool_agent.traces import run_attempts, summarize

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/teacher_grid.yaml")
parser.add_argument("--model", required=True)
args = parser.parse_args()

config = yaml.safe_load(open(args.config))
config["model"] = args.model
tasks = [(t, s) for t, s in read_manifest("train") if s < config["seeds_per_template"]]
run_dir = start_run("teacher-grid-" + args.model.split("/")[-1], config)

tokenizer = AutoTokenizer.from_pretrained(args.model)
llm = LLM(
    args.model,
    dtype="float16",
    tensor_parallel_size=config["tensor_parallel_size"],
    max_model_len=config["max_model_len"],
    gpu_memory_utilization=config["gpu_memory_utilization"],
    limit_mm_per_prompt={"image": 0, "video": 0},
    enforce_eager=True,
    seed=config["seed"],
)

summary = []
for thinking in (False, True):
    mode = "on" if thinking else "off"
    params = SamplingParams(**config["sampling"][mode], seed=config["seed"])

    def generate(prompts, params=params):
        outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
        return [list(o.outputs[0].token_ids) for o in outputs]

    records = run_attempts(
        generate, tokenizer, tasks, thinking, config["max_turns"], config["max_prompt_tokens"]
    )
    with open(run_dir / f"traces-thinking-{mode}.jsonl", "w") as f:
        for record in records:
            f.write(json.dumps(record, default=str) + "\n")
    for row in summarize(records):
        summary.append({"model": args.model, "thinking": mode, **row})
        print(summary[-1])

with open(run_dir / "summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0])
    writer.writeheader()
    writer.writerows(summary)

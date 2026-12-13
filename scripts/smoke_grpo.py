import argparse

import yaml

from grpo_tool_agent.smoke import run_smoke

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/smoke.yaml")
parser.add_argument("--vllm-mode", choices=["server", "colocate"])
args = parser.parse_args()

config = yaml.safe_load(open(args.config))
if args.vllm_mode:
    config["vllm_mode"] = args.vllm_mode
run_smoke(config)

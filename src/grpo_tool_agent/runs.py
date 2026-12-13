import subprocess
from datetime import datetime
from pathlib import Path

import yaml


def git_sha() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def start_run(name: str, config: dict, root: str = "runs") -> Path:
    run_dir = Path(root) / f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True)
    record = {"config": config, "seed": config["seed"], "git_sha": git_sha()}
    (run_dir / "run.yaml").write_text(yaml.safe_dump(record, sort_keys=False))
    return run_dir

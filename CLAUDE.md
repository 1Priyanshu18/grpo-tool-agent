# CLAUDE.md: working rules for grpo-tool-agent

Read `PROJECT_OVERVIEW.md` (what and why), `FEATURE_TRACKER.md` (status) and the latest entry of `DEVELOPMENT_LOG.md` before doing anything. `BLUEPRINT.md` holds the agreed plan.

## The owner
- The owner is a student building this as an Applied ML portfolio project, and is new to RL and agentic AI.
- Explain in plain words with everyday analogies, one decision at a time.
- After each step, give a 1–3 line plain summary.
- The owner does ALL Git and GitHub work (commits, pushes, repo settings). Claude never commits or pushes; it says when to commit and suggests a short message.
- Work only within the phase the owner has approved.
- Propose changes with options and a recommendation, and let the owner choose before changing a decision.
- Keep it simple and project-level: a working trained agent with honest, simple numbers, not a research study.

## Every session
1. Read the control-centre docs.
2. Do the work.
3. Update `FEATURE_TRACKER.md` and append a dated entry to `DEVELOPMENT_LOG.md` (what changed, why, what's next).
4. Before any commit, run `uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest`.

## Code style
The code must look like a careful person wrote it by hand, not like AI or agent output.
- Write the smallest code that works. Nothing "for later", and no defensive layers nobody needs.
- Use plain, basic Python: functions and simple classes, standard library first. No clever abstractions, registries, factories or deep inheritance.
- Comments only for a non-obvious *why*. No section banners, no narrating comments, no emoji.
- Docstrings only where behaviour isn't obvious from the name, and one line is enough. The exception is tool methods in `env.py`, which need TRL's `Args:` docstrings.
- Use specific names (`find_free_slot`, `check_move_event`), not generic ones (`process`, `handle_data`).
- Keep the layout flat: everything in `src/grpo_tool_agent/`. `scripts/` and `kaggle/` notebooks are thin wrappers.
- Tests check real behaviour, a handful per module. No tests of trivial wrappers.
- The README is written in a plain first-person project voice. No template sections, badges, walls of emoji or marketing tone.
- Make small, honest commits with plain messages as work happens, never one giant commit.

## Evaluation integrity
- Splits are TRAIN / VAL / TEST, frozen as files in `manifests/`. Never regenerate them silently.
- TEST templates never appear in TRAIN or VAL. Tests enforce this.
- TEST is run once, in the final evaluation. Never tune on it or look at it before then.
- Checkpoints and all settings are chosen on VAL only.
- One fixed seed per run. Report the numbers as they come.
- Hand-read 10 successful GRPO attempts per checkpoint to catch reward hacking.

## Engineering
- The package manager is uv. Use `uv add` / `uv add --dev`; never `pip install` locally.
- Do NOT declare `torch` as a dependency, because Kaggle ships its own CUDA build. vLLM is a Kaggle-only extra.
- Configs are YAML in `configs/`. Every run writes its config, seed and git SHA to `runs/<run_id>/`.
- Never commit traces, checkpoints, datasets or secrets (`kaggle.json`, `.env`, HF tokens). Traces go to a private HF dataset; the model goes to HF Hub.
- The owner pastes keys into services themselves. Never handle secrets in chat.

## Where things run
- **Windows laptop (CPU):** the environment, tasks, checkers, manifests, unit tests, tables and figures, the local demo and the laptop speed check.
- **Kaggle (T4 / 2× T4):** teacher traces, SFT, GRPO and evaluation. Notebooks clone the repo at a pinned commit, install it, and call one script.
- **Back in the repo:** small score files go to `results/` and are committed. Checkpoints go to HF Hub.

## Commands
```
uv sync               # create/update .venv
uv run pytest         # tests
uv run ruff check .   # lint
uv run ruff format .  # format
```

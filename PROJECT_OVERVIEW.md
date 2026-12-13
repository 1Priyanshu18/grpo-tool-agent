# Project overview

## What
Fine-tune a small open model (Qwen3.5-2B, thinking off) to do multi-step assistant work
(calendar, email, contacts, to-dos) inside a simulated workspace, in two stages:

1. SFT: copy checker-passed examples from a stronger teacher (Qwen3.5-9B).
2. GRPO: practise in the environment, graded pass/fail by a checker.

Then measure how close each stage gets to the teacher on task templates it has never seen.

## Why
- A private assistant on a laptop. The last project's 8B model was too slow to deploy
  without a GPU. Can a 2B model learn real assistant work by practising?
- Does practice beat copying? Base vs SFT vs GRPO-only vs SFT+GRPO.
- Big-model results at small cost: how close does 2B get to the teacher?

## How it fits together
- `WorkspaceEnv`: an in-memory fake office (contacts, calendar, inbox, to-dos) with 11 tools,
  built from a seed so the same seed always gives the same world.
- 32 task templates in 4 levels (single call, chain, recovery, ask/refuse), each with a checker
  that looks at the final world: the job is done and nothing else changed.
- Frozen TRAIN / VAL / TEST manifests. TEST uses 8 templates never seen in training and is run once.
- Training and evaluation run on Kaggle T4s; the environment, checkers and tests run on a CPU laptop.
- The final model ships to HF Hub with a Gradio demo (local CPU and a ZeroGPU Space).

The full agreed plan is in `BLUEPRINT.md`.

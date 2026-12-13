# grpo-tool-agent

I'm teaching a small model (Qwen3.5-2B) to do multi-step assistant work, like booking meetings,
answering email and keeping a to-do list, inside a simulated workspace. It first copies a bigger
teacher model (SFT), then practises with reinforcement learning (GRPO) and gets graded pass/fail
by a checker. The question is how close a model small enough for a laptop can get to the teacher.

Work in progress. The plan is in `BLUEPRINT.md`.

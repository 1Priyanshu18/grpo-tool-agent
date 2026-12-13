# Development log

## 2026-12-12: P0 setup

What changed:
- Control docs: `PROJECT_OVERVIEW.md`, `FEATURE_TRACKER.md`, this log.
- uv project (Python >=3.11): transformers 5.27, TRL 1.20, PEFT, datasets, PyYAML; ruff and pytest
  for dev; vLLM as a Linux-only `vllm` extra (it has no Windows wheels). torch is not declared.
- `smoke.py`: a toy 2-tool to-do env (`add_todo`, `complete_todo`) with a pass/fail reward, and
  `run_smoke`, which runs GRPO with `environment_factory`, LoRA r=16, fp16, beta=0 and vLLM.
- `runs.py`: every run writes its config, seed and git SHA to `runs/<run_id>/run.yaml`.
- `kaggle/smoke.ipynb`: clones a pinned commit, starts `trl vllm-serve` on GPU 0, trains on GPU 1;
  a colocate-mode cell is the fallback.
- 5 tests on the toy env (correct, partial, extra work, error message, tool schemas, seeding).

Why: the smoke test checks the riskiest piece first: does TRL's tool loop plus vLLM work on a T4?

Notes:
- In TRL 1.20, `environment_factory` is still marked experimental and needs transformers >= 5.2.
  Extra dataset columns reach `reset(**kwargs)`; tool exceptions go back to the model as text.
  `max_completion_length` counts the whole multi-turn conversation, tool results included.
- Qwen3's chat template renders the toy tools correctly (checked locally).
- Newer open models exist (Qwen3.5 0.8B/2B/4B/9B from March 2026, Qwen4-35B-A3B from December
  2026). The student/teacher choice is open with the owner.

Next: owner runs `git init`, creates the GitHub repo and pushes; then runs the notebook on Kaggle.

## 2026-12-13: switch to Qwen3.5

What changed:
- Student is now Qwen3.5-2B and teacher Qwen3.5-9B (owner's choice: newest small models only).
  The teacher upgrade candidate is Qwen3.5-27B-GPTQ-Int4. Qwen3.6 / Qwen3.8 only come in 27B+.
- `smoke.yaml`, the smoke notebook, the blueprint, overview and README updated to match.

Checked:
- Qwen3.5 is a hybrid (Gated DeltaNet linear attention + every 4th layer full attention) with a
  vision encoder. `AutoModelForCausalLM` loads it text-only (`Qwen3_5ForCausalLM`), so LoRA
  "all-linear" doesn't touch the vision tower.
- transformers 5.27 has pure-PyTorch fallbacks for its linear-attention and conv kernels, so it
  doesn't need extra GPU kernels. TRL 1.20 ships Qwen3.5 chat templates and its XML-style
  tool-call parser.
- The 2B chat template renders the toy tools with thinking off (2B defaults to non-thinking).
- The 9B weights (~18 GB in fp16) don't fit one T4, so the teacher runs split across 2× T4.

Not checked: a real 2B generation on the laptop. The download failed twice (network reset, then
no DNS). The Kaggle smoke test covers it.

New risk: Qwen3.5 was trained in bf16 and the T4 only does fp16. The smoke test shows whether
that is stable.

Next: owner creates the GitHub repo and pushes; then runs the smoke notebook on Kaggle.

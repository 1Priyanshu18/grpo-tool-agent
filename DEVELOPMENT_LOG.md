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

## 2026-12-13: smoke test on Kaggle

Six notebook versions to get a clean run. What each failed on:
- v1: the Kaggle kernel doesn't allow `!cmd &`. The vLLM server now starts with `subprocess.Popen`.
- v3: TRL treated every public env method as a tool, so the `is_solved` helper broke the schema.
  It is now `get_reward()`, which TRL uses as the reward itself, and a test checks the tool list.
  The colocate fallback also found GPU 0 still in use, because killing the shell left vLLM running.
  The server now runs in its own process group and the whole group is killed.
- v5: the vLLM server took 90% of GPU 0 by default and ran out of memory receiving the first weight
  update, and the trainer then hung. The notebook now passes `--gpu-memory-utilization 0.7`.
- v2 and v4 were cancelled before they ran.

v6 result (server mode, vLLM on GPU 0, training on GPU 1): 10 steps in 88 s, about 8 s a step.
- Qwen3.5-2B calls the tools correctly in fp16 and the env scores it. Mean reward is 1.0 on 9 steps
  and 0.75 on step 4.
- The one failure called `complete_TODO` (wrong case), got "tool not found" back, added the item
  anyway and told the user honestly that it couldn't mark the other one done. It scored 0, which
  is correct.
- Weight sync between trainer and server works every step.

Caveat: the toy task is too easy, so 9 of the 10 steps had all four attempts equal and nothing to
learn from. The one step with signal had a NaN gradient norm. With fp16 that is most likely the grad
scaler's first-step skip, but this run doesn't prove that the weights actually changed. P5 has to
watch the grad norm.

`trl vllm-serve` prints a deprecation notice and now wraps `vllm serve`. Left as is for now.

Next: P0 is done. P1 (WorkspaceEnv) waits for the owner's go-ahead.

## 2026-12-13: P1 WorkspaceEnv

What changed:
- `env.py`: `build_world(seed)` makes a fake office around a fixed today (Mon 2026-06-15):
  15-40 contacts (Faker `en_IN`), 10-30 non-overlapping weekday events between 09:00 and 18:00,
  20-50 emails from the last 20 days, and 5-15 to-dos (about 30% already done). Sent mail goes to
  a `sent` list, so checkers can see it.
- `WorkspaceEnv` has the 11 blueprint tools. Mistakes (unknown id, clash, unknown email, outside
  working hours, bad date format) raise errors whose message tells the model what to do next.
- Ids are short strings (`c3`, `e4`, `m7`, `t2`), so the model can't mix them up between kinds.
- Faker added as a dependency.

Decisions made while building:
- `complete_todo` takes the to-do's title, not an id. None of the 11 tools lists the to-dos, so the
  model would have no way to learn an id. If the title doesn't match, the error lists the open
  to-dos.
- Email bodies are short fixed English lines per subject. Faker's `en_IN` paragraphs are Latin
  filler, which would only confuse the model.
- Helpers are private (`_format_event`, `_get_event`) so TRL doesn't offer them as tools.
- `reset()` returns nothing. Telling the model today's date belongs in the task prompt (P2).

Tests: 7 new ones (seeded worlds and sizes, no overlapping events, exactly the 11 tools with valid
schemas, free-slot and clash, move/cancel errors, email recipients, to-do by title). 12 pass.

Next: P2 (32 templates, checkers, frozen manifests) after the owner's go-ahead.

# Feature tracker

## P0: setup and smoke test
- [x] Control docs (overview, tracker, log)
- [x] uv project, ruff, pytest
- [x] Toy 2-tool environment and smoke-test script
- [x] Kaggle smoke-test notebook
- [x] Repo created and first commit pushed (owner)
- [x] Smoke test run on Kaggle T4: 10 GRPO steps with `environment_factory` + vLLM (run 6)

## P1: WorkspaceEnv
- [x] Seeded world (contacts, calendar, inbox, to-dos)
- [x] 11 tools with `Args:` docstrings
- [x] Tests

## P2: tasks and checkers
- [x] 32 templates (8 per level) with generators and checkers
- [x] Checker tests (correct passes, wrong and side-effect fail)
- [x] Frozen TRAIN / VAL / TEST manifests (3,600 / 192 / 300)

## P3: teacher traces
- [ ] Teacher grid (2x2, 50 tasks each)
- [ ] Full traces, filtered, to private HF dataset

## P4: SFT
- [ ] SFT run, checkpoint picked on VAL

## P5: GRPO
- [ ] SFT+GRPO main run
- [ ] GRPO-only run

## P6: evaluation
- [ ] TEST run for 5 systems
- [ ] Laptop speed check

## P7: shipping
- [ ] Gradio demo (local + ZeroGPU Space)
- [ ] HF model card and README

## Broken / open
- The L4 checkers only look for simple signals (nothing changed, plus a "?", both candidate names,
  or refusal words). A model could learn to game them, so the P5 hand-reading must look at L4.
- The checker needs the final reply, which `get_reward()` can't see. In P5 the reward is a
  function that takes TRL's `environments` argument along with the completions.
- fp16 stability with Qwen3.5 is not proven yet. The toy task is too easy (39 of 40 attempts
  solved), so only one step out of ten had a learning signal, and that step's gradient norm was
  NaN. That is probably the fp16 grad scaler skipping its first step, but it may be a real
  overflow. P5 must check that the grad norm settles to normal numbers.
- `trl vllm-serve` is deprecated (it still works). It may need to become `vllm serve` later.

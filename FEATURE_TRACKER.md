# Feature tracker

## P0: setup and smoke test
- [x] Control docs (overview, tracker, log)
- [x] uv project, ruff, pytest
- [x] Toy 2-tool environment and smoke-test script
- [x] Kaggle smoke-test notebook
- [ ] Repo created and first commit pushed (owner)
- [ ] Smoke test run on Kaggle T4: 10 GRPO steps with `environment_factory` + vLLM

## P1: WorkspaceEnv
- [ ] Seeded world (contacts, calendar, inbox, to-dos)
- [ ] 11 tools with `Args:` docstrings
- [ ] Tests

## P2: tasks and checkers
- [ ] 32 templates (8 per level) with generators and checkers
- [ ] Checker tests (correct passes, wrong and side-effect fail)
- [ ] Frozen TRAIN / VAL / TEST manifests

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
- Not yet checked: Qwen3.5-2B generating a real tool call (the laptop lost internet mid-download).
  The Kaggle smoke test covers it.

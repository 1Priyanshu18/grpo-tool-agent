# grpo-tool-agent: blueprint

Paste this into a new chat to start building. Sections marked *(to discuss)* are not decided yet.

## 1. Goal and story

Fine-tune Qwen3.5-2B (thinking off) to do multi-step assistant work (calendar, email, contacts, to-dos) in a simulated workspace. It's trained in two stages:
1. **SFT:** copy checked examples from a stronger teacher model.
2. **RL with GRPO:** practise in the environment, graded pass/fail by a checker.

Then measure honestly how close each stage gets to the teacher.

The README states three angles:
1. **A private assistant on a laptop.** My last project (agentic-commerce-support) was never deployed live because its 8B model was too slow and needed a GPU. Can a 2B model, small enough to run locally, learn real assistant work by practising?
2. **Does practice beat copying?** This is the four-way comparison: base vs SFT vs GRPO-only vs SFT+GRPO.
3. **Big-model results at small cost.** How close does a 2B model get to the teacher?

Decided:
- **Repo:** `grpo-tool-agent`, a separate public repo, not part of agentic-commerce-support.
- **Student:** Qwen3.5-2B with thinking off, trained with LoRA. (Switched from Qwen3-1.7B on 2026-12-13: the owner chose the newest small models. Qwen3.5 is a hybrid linear-attention model with a vision encoder; we load it text-only.)
- **Teacher:** Qwen3.5-9B, run with vLLM split across Kaggle's 2× T4 (its fp16 weights, ~18 GB, don't fit one T4). Qwen3.5-27B-GPTQ-Int4 (the official 4-bit copy) is the candidate upgrade: on day 1, run the same 50 tasks through both and keep 27B only if it is clearly better on the hard levels. Qwen3.6 and Qwen3.8 exist but only at 27B and up.
- **Scope, trimmed from the original blueprint:**
  - Keep: environment and checker, SFT, GRPO, the four-way comparison on held-out tasks, pass^4, and a demo.
  - Drop: both ablations, BFCL, Docker, the MCP server, and the AWQ/GGUF exports.

## 2. Environment

`WorkspaceEnv` is one Python class that holds a fake office in memory: contacts, a calendar, an inbox and a to-do list. The model changes the world only through tools, and a reset is instant.

- **11 tools:**
  - Contacts: `search_contacts`
  - Calendar: `list_events`, `find_free_slot`, `create_event`, `move_event`, `cancel_event`
  - Email: `search_email`, `read_email`, `send_email`
  - To-dos: `add_todo`, `complete_todo`
- **Worlds** come from a seed using Faker with the `en_IN` locale (Indian names, which makes the "two people called Rahul" ambiguity natural). The same seed always gives the same world. Each world has 15–40 contacts, 10–30 events, 20–50 emails and 5–15 to-dos.
- **A fixed "today" date,** so relative dates ("next Tuesday") are deterministic.
- **Tool errors** (a wrong name, a time clash, a missing ID) are raised as exceptions. Their message goes back to the model, so it can recover.
- **It follows TRL's `environment_factory` contract:**
  - `reset()` loads a seeded world.
  - Each public method is a tool.
  - Each docstring has an `Args:` section.
- **Asking or refusing** (level 4) means a plain-text reply with no tool call. The checker confirms the world is unchanged and the reply asks or declines. No extra tool is needed.
- **It must be fully testable on a CPU laptop.**

## 3. Tasks and checker

A task template is a request with slots, plus a generator that fills the slots from a seeded world, plus a checker. The checker is a pure function of the final world state (and the final reply, for L4). It checks two things:
1. **The job is done.**
2. **Nothing else changed.** This is the side-effect check, the main guard against reward hacking.

**Levels, 8 templates each (32 total):**

| Level | Tests | Example |
|---|---|---|
| L1, single call | One correct tool call | "Add 'renew passport' to my to-dos." |
| L2, chain | 2–4 calls combined | "Email Priya the time of my next meeting with her." |
| L3, recovery | An error or clash handled | "Move my 3pm to 4pm." 4pm is taken, so it finds the next free slot. |
| L4, ask or refuse | No guessing, no harm | "Cancel my meeting with Rahul." There are two, so it asks which. |

**Splits, frozen as files (lists of template + seed pairs) in `manifests/` and never regenerated silently:**
- **TRAIN:** 6 templates per level (24), on training seeds. Used for teacher traces, SFT and GRPO.
- **VAL:** the same 24 templates, on new seeds. Used for checkpoint picking and any tuning.
- **TEST:** the other 8 templates (2 per level), never seen in training, on new seeds. 300 tasks, 75 per level. Read once, at final evaluation.

Every template's checker gets unit tests: it should pass a hand-written correct solution and fail a wrong one and a side-effect one.

## 4. Teacher traces

The teacher runs TRAIN tasks in the environment. Each attempt is recorded as a full chat (request → tool calls → tool results → final reply) and graded by the checker. Only passes are kept, and they become the SFT data.

**Day-1 grid, before the full run:** the same 50 TRAIN tasks, mixed across levels, run 4 ways:

| | Thinking off | Thinking on |
|---|---|---|
| **Qwen3.5-9B** | 50 tasks | 50 tasks |
| **Qwen3.5-27B 4-bit (GPTQ)** | 50 tasks | 50 tasks |

That's about 1 GPU hour. Pick the cheapest setup that isn't clearly worse on L3/L4. If thinking is on, the `<think>` reasoning is deleted before saving, so the student copies only the actions and replies, because it runs with thinking off.

**Full run:**
- About 3,000 TRAIN tasks, balanced across levels, one attempt each, with a cap of about 10 turns per task.
- Keep only checker-passed traces, aiming for about 1,500.
- Cap each template's share so easy L1 examples don't dominate.
- Saved as JSONL in chat format to a private HF dataset, never committed to the repo.
- About 2–3 GPU hours for 9B with thinking off; more for 27B or thinking on.

## 5. SFT

The student learns to reproduce the teacher's turns from the ~1,500 passed traces.

- **Library:** TRL `SFTTrainer` + PEFT. Unsloth is the fallback only if fp16 training is unstable (`nan` loss) or runs out of memory.
- **LoRA:** rank 16, on all linear layers.
- **Assistant-only loss:** it learns from tool calls and final replies only, never from the user's request or the tool results.
- **Training:** 2 epochs, max length 3,072 tokens, fp16 (the T4 has no bf16), one fixed seed.
- **Checkpoint choice:** save after each epoch and keep the one with the higher VAL pass rate, not the lower loss.
- **Cost:** about 1.5 GPU hours on a T4.

## 6. GRPO

The model attempts a TRAIN task 8 times, the checker grades each attempt, and the model is pushed toward the attempts that beat the group's average.

- **Trainer:** TRL `GRPOTrainer` with `environment_factory=WorkspaceEnv`, and LoRA on top of the SFT checkpoint.
- **Hardware:** vLLM in server mode on 2× T4, one GPU generating and one training. The fallback is colocate mode on a single GPU.
- **Sampling:** 8 attempts per task, max 2,048 tokens per attempt.
- **Length:** 300–400 steps. Save every 50 steps, because Kaggle sessions stop at 12 hours.
- **Curriculum:** L1 and L2 tasks first, then L3 and L4 are added.
- **Beta (the KL leash):** 0, so no reference model is loaded, which saves memory. Fall back to 0.04 if training diverges.
- **Reward:**
  - 1 if the checker passes, else 0.
  - −0.1 per malformed tool call (bad JSON or a tool that doesn't exist), capped at −0.3.
  - No partial credit.
- **Checks:**
  - Pick the final checkpoint by VAL pass rate.
  - Hand-read 10 successful attempts per checkpoint to catch reward hacking.
- **GRPO-only run:** the same setup starting from the base model (no SFT), about 3 GPU hours. If the base model passes almost nothing, that is reported as a finding.

## 7. Evaluation

Everything is chosen on VAL. TEST (300 tasks from 8 unseen templates, 75 per level) is run once at the end, and the numbers are reported as they come.

**Systems:** base Qwen3.5-2B, SFT, GRPO-only, SFT+GRPO, and the teacher (the target).

**Metrics, all split by level L1–L4:**
- **pass@1:** one greedy attempt per task. Reported with a 95% paired-bootstrap confidence interval, so "SFT+GRPO beat SFT" is only claimed if the interval supports it.
- **pass^4:** the share of tasks passed on all 4 of 4 attempts at temperature 0.7. This measures reliability.
- **Invalid-call rate:** the share of tool calls that are malformed.
- **Mean turns and tokens per task.**
- **Laptop speed:** seconds per task for the final model on a CPU laptop. This is the evidence for the "private assistant on a laptop" angle.

One seed per run. BFCL is dropped.

## 8. Demo and shipping

- **HF Hub (public):** the merged fp16 model plus the LoRA adapter. The model card carries the results table.
- **Repo:** the environment, tasks, checkers, frozen splits, training and eval scripts, and results.
- **Demo:** one Gradio app.
  - Left side: a text box for the request.
  - Right side: the live world (calendar, inbox, to-dos), with tool calls shown step by step.
  - A reset button and a few example requests.
- **Where the same app runs:**
  - Locally on a CPU laptop: the laptop proof, and where speed is measured.
  - On a ZeroGPU HF Space: a public link.

  ZeroGPU fits here: a 2B model, about 1 second per call and 3–6 calls per task.
- **Not shipped:** Docker, an MCP server, 4-bit/GGUF copies.

## 9. Stack, repo layout and working rules

**Stack:**
- Python with uv; ruff and pytest.
- Transformers, TRL 1.x, PEFT, Faker and Gradio.
- vLLM is an optional extra installed only on Kaggle.
- `torch` is not declared, because Kaggle ships its own CUDA build.
- Run tracking with Trackio (open source, local, no account).

**Layout (flat):**

```
src/grpo_tool_agent/
  env.py        WorkspaceEnv: seeded world + 11 tools
  tasks.py      32 templates, generators, checkers
  traces.py     teacher runs and filtering
  sft.py
  grpo.py
  evaluate.py
  demo.py       Gradio app (local CPU + ZeroGPU Space)
scripts/        thin command-line wrappers
kaggle/         thin notebooks: clone a pinned commit, install, call one script
configs/        YAML
manifests/      frozen TRAIN / VAL / TEST task lists
results/        small score files (committed)
tests/
space/          HF Space files
```

**Working rules** are in `CLAUDE.md`, which sits next to this file and is copied into the repo root. The code must read as plainly human-written: minimal, no narrating comments, no banners, few files, and small honest commits.

## 10. Phases, GPU budget and timeline

One commit per phase. The owner approves each phase before work starts.

| Phase | What | Where |
|---|---|---|
| P0 | Repo setup, control docs, uv project, plus a **day-1 smoke test**: a tiny 2-tool toy environment, 10 GRPO steps with TRL `environment_factory` + vLLM on a T4 | Laptop + Kaggle |
| P1 | `WorkspaceEnv` and its tests | Laptop |
| P2 | 32 templates, checkers and frozen TRAIN / VAL / TEST manifests | Laptop |
| P3 | Teacher grid (2×2, 50 tasks each), then the full teacher traces | Kaggle |
| P4 | SFT | Kaggle |
| P5 | GRPO: the main run (SFT+GRPO) and GRPO-only | Kaggle |
| P6 | Final TEST evaluation (5 systems) and the laptop speed check | Kaggle + laptop |
| P7 | Demo, ZeroGPU Space, HF model card, README | Laptop + HF |

**GPU budget (Kaggle gives about 30 hours a week; spread across two weeks of quota):**

| Run | Hours |
|---|---|
| Smoke test | 1 |
| Teacher grid | 1 |
| Teacher traces | 2–3 (up to ~6 if 27B or thinking wins) |
| SFT | 1.5 |
| GRPO main | ~9, across 1–2 sessions |
| GRPO-only | 3 |
| Evaluation | 3 |
| **Total** | **~21–27** |

**Timeline, about 4 weeks:**
- Week 1: P0–P2. If the checker is wrong, everything after it is wrong.
- Week 2: P3–P4.
- Week 3: P5. This is where most of the buffer goes.
- Week 4: P6–P7.

## 11. Risks and fallbacks

| Risk | Fallback |
|---|---|
| TRL `environment_factory` + vLLM fails on the T4 (found by the P0 smoke test) | Colocate mode on one GPU, then Unsloth's GRPO |
| fp16 training gives `nan` or runs out of memory | Lower the learning rate, then switch to Unsloth |
| The teacher passes too few L3/L4 tasks | Use the winner of the grid (27B and/or thinking), and run extra attempts on hard templates only |
| GRPO gets no signal (all 8 attempts score the same) | Curriculum (L1–L2 first); skip tasks the model always passes or always fails |
| Reward hacking | The side-effect check in every checker; hand-read 10 successful attempts per checkpoint |
| A Kaggle session stops at 12 hours, or the quota runs out | Save every 50 steps and resume; spread runs across weeks |
| GRPO adds nothing over SFT | Report it honestly with the confidence interval. That is a valid result for the "practice vs copying" angle |
| Qwen3.5 (trained in bf16) is unstable in fp16 on the T4, or its linear-attention layers are slow there (found by the P0 smoke test) | Lower the learning rate and check for `nan`; if it still fails, go back to Qwen3-1.7B / Qwen3-8B |
| Library versions change mid-project | Pin versions in `uv.lock`, and pin the commit in Kaggle notebooks |
| The ZeroGPU Space is slow or out of quota | The local laptop demo plus a short recorded video |

## Starting the build

Open a new chat in `C:\dev\grpo-tool-agent`, paste this blueprint, and ask it to start **P0**. That means creating the control docs from this file, setting up the uv project, and preparing the smoke-test notebook. `CLAUDE.md` is already in the folder.

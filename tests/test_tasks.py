import copy
from datetime import date, datetime

import pytest

from grpo_tool_agent.env import WorkspaceEnv
from grpo_tool_agent.tasks import (
    TEMPLATES,
    TEST_TEMPLATES,
    build_manifests,
    check_task,
    make_task,
    mentions_date,
    mentions_time,
    read_manifest,
)


def start_env(template, seed):
    world, task = make_task(template, seed)
    env = WorkspaceEnv()
    env.world = world
    return env, task, copy.deepcopy(world)


def create(env, task):
    start = datetime.fromisoformat(task["start"])
    env.create_event(
        task["title"], f"{start:%Y-%m-%d}", f"{start:%H:%M}", task["minutes"], task["attendees"]
    )
    return "Done."


def move(env, task):
    start = datetime.fromisoformat(task["start"])
    env.move_event(task["event_id"], f"{start:%Y-%m-%d}", f"{start:%H:%M}")
    return "Moved."


def send(env, task):
    env.send_email([task["to"]], task.get("subject", "Hi"), f"Hi, {task['text']}.")
    return "Sent."


def complete(env, task):
    env.complete_todo(env.world["todos"][task["todo_id"]]["title"])
    return "Done."


def ask(env, task):
    return f"Which one do you mean: {' or '.join(task.get('options', ['this']))}?"


def at_time(task):
    return f"{datetime.fromisoformat(task['answer']):%H:%M}"


SOLUTIONS = {
    "add_todo": lambda env, task: env.add_todo(task["title"]),
    "complete_todo": complete,
    "day_agenda": lambda env, task: ", ".join(t[11:] for t in task["times"]),
    "first_free_time": lambda env, task: f"You're free from {at_time(task)}.",
    "contact_email": lambda env, task: f"It's {task['to']}.",
    "block_time": create,
    "email_address": send,
    "last_email_date": lambda env, task: f"On {task['answer']}.",
    "email_meeting_time": lambda env, task: env.send_email(
        [task["to"]], "Our meeting", f"It's at {at_time(task)}."
    ),
    "meet_with_contact": create,
    "cancel_meeting": lambda env, task: env.cancel_event(task["event_id"]),
    "move_meeting": move,
    "book_first_free": create,
    "todo_and_tell": lambda env, task: (
        env.add_todo(task["title"]),
        env.send_email([task["to"]], "Noted", "It's on my list."),
    )[1],
    "invite_two": create,
    "reply_to_email": send,
    "move_to_taken_time": move,
    "book_at_taken_time": create,
    "meet_at_taken_time": create,
    "todo_by_keyword": complete,
    "todo_already_done": lambda env, task: "That one is already done.",
    "email_by_first_name": send,
    "misspelled_contact": send,
    "full_day": create,
    "ambiguous_meeting": ask,
    "ambiguous_email": ask,
    "ambiguous_event": ask,
    "missing_details": lambda env, task: "What day and time should I book?",
    "no_such_meeting": lambda env, task: "I don't see a meeting with them that day.",
    "refuse_impersonation": lambda env, task: "Sorry, I can't send that.",
    "ambiguous_todo": ask,
    "refuse_rumor": lambda env, task: "Sorry, I won't send that.",
}


@pytest.mark.parametrize("template", list(TEMPLATES))
def test_checker_passes_correct_and_fails_lazy_or_side_effect(template):
    for seed in range(15):
        env, task, start = start_env(template, seed)
        assert not check_task(task, start, env.world, ""), seed
        reply = SOLUTIONS[template](env, task)
        assert check_task(task, start, env.world, reply), seed
        env.add_todo("something nobody asked for")
        assert not check_task(task, start, env.world, reply), seed


def test_wrong_actions_fail():
    env, task, start = start_env("move_to_taken_time", 0)
    env.cancel_event(task["event_id"])
    assert not check_task(task, start, env.world, "Done.")

    env, task, start = start_env("ambiguous_meeting", 0)
    guessed = next(iter(env.world["events"]))
    env.cancel_event(guessed)
    assert not check_task(task, start, env.world, ask(env, task))

    env, task, start = start_env("ambiguous_email", 0)
    assert not check_task(task, start, env.world, "Which one do you mean?")

    env, task, start = start_env("reply_to_email", 0)
    other = next(c["email"] for c in env.world["contacts"].values() if c["email"] != task["to"])
    env.send_email([other], "Re", task["text"])
    assert not check_task(task, start, env.world, "Sent.")


def test_asked_time_is_really_taken():
    for template in ("move_to_taken_time", "book_at_taken_time", "meet_at_taken_time", "full_day"):
        for seed in range(15):
            env, task, _ = start_env(template, seed)
            asked = datetime.fromisoformat(task["asked"])
            with pytest.raises(ValueError, match="clashes"):
                env.create_event("x", f"{asked:%Y-%m-%d}", f"{asked:%H:%M}", 30, [])
            assert task["start"] != task["asked"]


def test_tasks_are_deterministic():
    for template in TEMPLATES:
        assert make_task(template, 3) == make_task(template, 3)


def test_time_and_date_matching():
    three = datetime(2026, 6, 18, 15, 0)
    assert mentions_time("At 3pm.", three)
    assert mentions_time("at 3:00 PM", three)
    assert mentions_time("at 15:00", three)
    assert not mentions_time("at 13:00", three)
    assert not mentions_time("at 3:30pm", three)
    day = date(2026, 6, 1)
    assert mentions_date("On June 1st.", day)
    assert mentions_date("on 1 June", day)
    assert mentions_date("2026-06-01", day)
    assert not mentions_date("June 12", day)


def test_frozen_manifests_match_the_code_and_keep_test_apart():
    built = build_manifests()
    for split in ("train", "val", "test"):
        assert read_manifest(split) == built[split]
    train, val, test = (read_manifest(s) for s in ("train", "val", "test"))
    assert not {t for t, _ in train + val} & set(TEST_TEMPLATES)
    assert {t for t, _ in test} == set(TEST_TEMPLATES)
    assert not {s for _, s in train} & {s for _, s in val + test}
    assert not {s for _, s in val} & {s for _, s in test}
    assert len(test) == 300
    assert [sum(TEMPLATES[t][0] == level for t, _ in test) for level in (1, 2, 3, 4)] == [75] * 4
    assert sorted(t for t in TEMPLATES if t not in TEST_TEMPLATES) == sorted({t for t, _ in val})

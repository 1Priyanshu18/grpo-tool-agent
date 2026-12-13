import inspect
from datetime import datetime

import pytest
from transformers.utils import get_json_schema

from grpo_tool_agent.env import WorkspaceEnv, build_world


def make_env(seed=0):
    env = WorkspaceEnv()
    env.reset(seed=seed)
    return env


def quiet_day_env():
    """A world whose only event on 2026-06-16 is 10:00-11:00."""
    env = make_env()
    env.world["events"] = {
        "e1": {
            "title": "Budget review",
            "start": datetime(2026, 6, 16, 10, 0),
            "end": datetime(2026, 6, 16, 11, 0),
            "attendees": [],
        }
    }
    return env


def test_same_seed_same_world_and_sizes_in_range():
    assert build_world(5) == build_world(5)
    assert build_world(5) != build_world(6)
    for seed in range(20):
        world = build_world(seed)
        assert 15 <= len(world["contacts"]) <= 40
        assert 10 <= len(world["events"]) <= 30
        assert 20 <= len(world["emails"]) <= 50
        assert 5 <= len(world["todos"]) <= 15
        emails = [c["email"] for c in world["contacts"].values()]
        assert len(emails) == len(set(emails))


def test_generated_events_never_overlap():
    for seed in range(20):
        events = sorted(build_world(seed)["events"].values(), key=lambda e: e["start"])
        for before, after in zip(events, events[1:], strict=False):
            assert before["end"] <= after["start"]


def test_tools_are_the_eleven_from_the_blueprint():
    # TRL exposes every public method except reset and get_reward as a tool.
    names = [
        name
        for name, _ in inspect.getmembers(WorkspaceEnv, inspect.isfunction)
        if not name.startswith("_") and name not in ("reset", "get_reward")
    ]
    assert sorted(names) == [
        "add_todo",
        "cancel_event",
        "complete_todo",
        "create_event",
        "find_free_slot",
        "list_events",
        "move_event",
        "read_email",
        "search_contacts",
        "search_email",
        "send_email",
    ]
    for name in names:
        get_json_schema(getattr(WorkspaceEnv, name))


def test_free_slot_skips_busy_time_and_create_refuses_a_clash():
    env = quiet_day_env()
    assert env.find_free_slot("2026-06-16", 60, after="09:30") == "Free: 2026-06-16 11:00-12:00"
    with pytest.raises(ValueError, match="clashes with e1"):
        env.create_event("Lunch", "2026-06-16", "10:30", 60, [])
    assert list(env.world["events"]) == ["e1"]
    env.create_event("Lunch", "2026-06-16", "11:00", 60, [])
    assert len(env.world["events"]) == 2


def test_move_keeps_length_and_bad_ids_raise():
    env = quiet_day_env()
    env.move_event("e1", "2026-06-17", "15:30")
    assert env.world["events"]["e1"]["end"] == datetime(2026, 6, 17, 16, 30)
    with pytest.raises(ValueError, match="09:00 and 18:00"):
        env.move_event("e1", "2026-06-17", "17:30")
    with pytest.raises(ValueError, match="No event with id 'e9'"):
        env.cancel_event("e9")


def test_email_only_goes_to_known_contacts():
    env = make_env()
    known = next(iter(env.world["contacts"].values()))["email"]
    with pytest.raises(ValueError, match="Unknown recipient"):
        env.send_email(["someone@nowhere.com"], "Hi", "Hello")
    env.send_email([known], "Hi", "Hello")
    assert env.world["sent"] == [{"to": [known], "subject": "Hi", "body": "Hello"}]


def test_complete_todo_by_title_and_error_lists_open_items():
    env = make_env()
    env.world["todos"] = {
        "t1": {"title": "call the bank", "done": False},
        "t2": {"title": "renew passport", "done": True},
    }
    env.complete_todo("Call the bank")
    assert env.world["todos"]["t1"]["done"]
    env.add_todo("buy milk")
    with pytest.raises(ValueError, match=r"Open to-dos: \['buy milk'\]"):
        env.complete_todo("renew passport")

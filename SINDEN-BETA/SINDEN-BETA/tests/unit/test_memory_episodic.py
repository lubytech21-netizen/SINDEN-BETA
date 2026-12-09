import pytest

from sinden.memory.episodic import EpisodicMemory


def test_episodic_memory_appends_and_filters():
    memory = EpisodicMemory()
    memory.append("s1", "decision", {"choice": "A"})
    memory.append("s1", "result", {"ok": True})
    memory.append("s2", "decision", {"choice": "B"})
    assert memory.count() == 3
    assert len(memory.list_events("s1")) == 2
    assert len(memory.list_events("s1", kind="decision")) == 1


def test_episodic_memory_limit_returns_latest():
    memory = EpisodicMemory()
    for value in range(4):
        memory.append("s1", "step", {"value": value})
    events = memory.list_events("s1", limit=2)
    assert [event.payload["value"] for event in events] == [2, 3]


def test_episodic_memory_defensive_copy():
    memory = EpisodicMemory()
    payload = {"values": [1]}
    memory.append("s1", "event", payload)
    payload["values"].append(2)
    assert memory.list_events("s1")[0].payload == {"values": [1]}


def test_episodic_memory_rejects_invalid_input():
    memory = EpisodicMemory()
    with pytest.raises(ValueError):
        memory.append("", "event", {})

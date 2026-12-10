from sinden.memory.working import WorkingMemory


def test_working_memory_is_session_scoped():
    memory = WorkingMemory()
    memory.set("s1", "topic", "AI")
    assert memory.get("s1", "topic") == "AI"
    assert memory.get("s2", "topic") is None


def test_working_memory_returns_copies():
    memory = WorkingMemory()
    original = {"items": [1, 2]}
    memory.set("s1", "data", original)
    original["items"].append(3)
    result = memory.get("s1", "data")
    assert result == {"items": [1, 2]}
    result["items"].append(4)
    assert memory.get("s1", "data") == {"items": [1, 2]}


def test_working_memory_delete_and_clear():
    memory = WorkingMemory()
    memory.set("s1", "a", 1)
    assert memory.delete("s1", "a") is True
    assert memory.delete("s1", "a") is False
    memory.set("s1", "b", 2)
    memory.clear("s1")
    assert memory.snapshot("s1") == {}

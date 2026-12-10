import pytest

from sinden_beta.agent.memory_context import MemoryContextBuilder
from sinden_beta.agent.context_compressor import ContextCompressor


class FakeStore:
    def search_memories(self, user_id, query, limit):
        self.owner = user_id
        return [
            {
                "kind": "preference",
                "content": "User prefers persistent memory.",
            },
            {
                "kind": "project",
                "content": "SINDEN uses MongoDB.",
            },
        ][:limit]

    def get_conversation_page(self, session_id, user_id, limit, before_id=None):
        self.session = session_id
        self.history_owner = user_id
        return {
            "items": [
                {"role": "user", "content": "Continue SINDEN."},
                {"role": "assistant", "content": "Ready."},
            ][:limit],
            "has_more": False,
            "next_cursor": None,
        }


@pytest.fixture
def builder():
    store = FakeStore()
    engine = ContextCompressor()
    return MemoryContextBuilder(store, engine), store


def test_build_context_preserves_all_messages_without_token_budget(builder):
    context, store = builder

    result = context.build(
        "user-a", "session-a", "SINDEN MongoDB",
        "You are SINDEN.",
    )

    assert result["memory_count"] == 2
    assert result["history_count"] == 2
    assert result["prepared_count"] == 4
    assert "persistent memory" in result["messages"][0]["content"]
    assert result["messages"][-2]["content"] == "Ready."
    assert result["messages"][-1]["content"] == "SINDEN MongoDB"
    assert store.owner == "user-a"
    assert store.history_owner == "user-a"


@pytest.mark.parametrize(
    "user_id,session_id,query,system_prompt",
    [
        ("", "session", "query", "system"),
        ("user", "", "query", "system"),
        ("user", "session", "", "system"),
        ("user", "session", "query", ""),
    ],
)
def test_build_context_rejects_empty_inputs(
    builder, user_id, session_id, query, system_prompt
):
    context, _ = builder

    with pytest.raises(ValueError):
        context.build(
            user_id, session_id, query, system_prompt
        )


def test_build_context_includes_current_user_query(builder):
    context, _ = builder

    result = context.build(
        "user-a",
        "session-a",
        "What is the latest SINDEN status?",
        "You are SINDEN.",
    )

    assert result["messages"][-1] == {
        "role": "user",
        "content": "What is the latest SINDEN status?",
    }

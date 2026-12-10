from sinden_beta.agent.context_compressor import ContextCompressor


def test_preserves_all_messages_in_original_order():
    engine = ContextCompressor()

    messages = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Old message"},
        {"role": "assistant", "content": "Old response"},
        {"role": "user", "content": "Latest request"},
    ]

    result = engine.prepare_context(messages)

    assert result == messages
    assert len(result) == len(messages)


def test_preserves_long_messages_without_token_budget():
    engine = ContextCompressor()

    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "X" * 100000},
    ]

    result = engine.prepare_context(messages)

    assert result == messages
    assert len(result[1]["content"]) == 100000


def test_rejects_invalid_message_structure():
    engine = ContextCompressor()

    try:
        engine.prepare_context([{"role": "user"}, "invalid"])
    except TypeError:
        pass
    else:
        raise AssertionError("Expected TypeError")

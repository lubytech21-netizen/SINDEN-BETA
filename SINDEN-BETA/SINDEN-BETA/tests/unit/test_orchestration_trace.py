import pytest

from sinden.agent.orchestration.trace import ExecutionTrace


def test_trace_appends_events_in_sequence():
    trace = ExecutionTrace("trace-1", session_id="session-1")

    first = trace.append(
        "model_requested",
        iteration=1,
        payload={"model": "local"},
    )
    second = trace.append(
        "tool_completed",
        iteration=1,
        payload={"tool": "workspace_read"},
    )

    assert first.sequence == 1
    assert second.sequence == 2
    assert trace.event_count == 2


def test_trace_preserves_event_order():
    trace = ExecutionTrace("trace-2")

    trace.append("model_requested", iteration=1)
    trace.append("tool_started", iteration=1)
    trace.append("tool_completed", iteration=1)
    trace.append("model_requested", iteration=2)

    assert [event.kind for event in trace.events] == [
        "model_requested",
        "tool_started",
        "tool_completed",
        "model_requested",
    ]


def test_trace_payload_is_immutable():
    trace = ExecutionTrace("trace-3")
    source = {"nested": {"values": [1, 2]}}

    event = trace.append("test", payload=source)

    source["nested"]["values"].append(3)

    assert event.payload["nested"]["values"] == (1, 2)

    with pytest.raises(TypeError):
        event.payload["new"] = "value"

    with pytest.raises(TypeError):
        event.payload["nested"]["new"] = "value"


def test_trace_to_dict_returns_mutable_copy():
    trace = ExecutionTrace("trace-4")
    trace.append(
        "tool_completed",
        payload={"result": {"items": [1, 2]}},
    )

    snapshot = trace.to_dict()
    snapshot["events"][0]["payload"]["result"]["items"].append(3)

    assert trace.to_dict()["events"][0]["payload"]["result"]["items"] == [
        1, 2
    ]


def test_trace_rejects_invalid_payload_values():
    trace = ExecutionTrace("trace-5")

    with pytest.raises(ValueError, match="Unsupported"):
        trace.append("invalid", payload={"value": object()})


def test_trace_rejects_non_finite_numbers():
    trace = ExecutionTrace("trace-6")

    with pytest.raises(ValueError, match="Unsupported"):
        trace.append("invalid", payload={"value": float("nan")})


def test_trace_requires_valid_identity():
    with pytest.raises(ValueError, match="trace_id"):
        ExecutionTrace(" ")

    with pytest.raises(ValueError, match="session_id"):
        ExecutionTrace("trace-7", session_id=" ")


def test_trace_rejects_invalid_iteration():
    trace = ExecutionTrace("trace-8")

    with pytest.raises(ValueError, match="iteration"):
        trace.append("model_requested", iteration=-1)


def test_trace_events_are_snapshot_based():
    trace = ExecutionTrace("trace-9")
    trace.append("first")

    snapshot = trace.events
    trace.append("second")

    assert len(snapshot) == 1
    assert len(trace.events) == 2

import pytest

from sinden.security import AuditLogger


def test_reserved_audit_fields_cannot_be_overridden():
    audit = AuditLogger()

    with pytest.raises(ValueError, match="Reserved audit fields"):
        audit.record("normal_event", event="forged_event")


def test_nested_return_values_cannot_mutate_stored_audit():
    audit = AuditLogger()
    entry = audit.record("test", metadata={"items": ["original"]})

    entry["metadata"]["items"].append("tampered")
    stored = audit.list_events()

    assert stored[0]["metadata"]["items"] == ["original"]


def test_list_events_returns_deep_copies():
    audit = AuditLogger()
    audit.record("test", metadata={"value": 1})

    events = audit.list_events()
    events[0]["metadata"]["value"] = 99

    assert audit.list_events()[0]["metadata"]["value"] == 1

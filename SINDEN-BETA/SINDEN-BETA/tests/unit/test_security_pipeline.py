from datetime import datetime, timedelta, timezone
from pathlib import Path
from sinden.agent.orchestration.identity import ExecutionIdentity
from sinden.agent.orchestration.journal import (
    ExecutionJournal,
    ExecutionState,
)

import pytest

from sinden.agent.orchestration import (
    DispatcherSecurityPipeline,
    ToolOutcomeStatus,
)
from sinden.llm import ToolCall, ToolDefinition
from sinden.runtime import ExecutionContext, Deadline
from sinden.security import (
    ApprovalManager,
    AuditLogger,
    ExecutionScope,
    OwnerAuthority,
    SecurityGate,
    SecurityPolicy,
)
from sinden.tools import (
    ToolDispatcher,
    ToolExecutor,
    ToolRegistry,
    ToolSpec,
)


def make_pipeline(handler=None):
    workspace = str(Path.cwd().resolve())
    audit = AuditLogger()

    policy = SecurityPolicy(
        allowed_tools=("workspace_read",),
        authorized_workspaces=(workspace,),
    )

    authority = OwnerAuthority("owner", audit)
    authority.grant(
        "owner",
        "read",
        "project",
        datetime.now(timezone.utc) + timedelta(minutes=10),
    )

    gate = SecurityGate(
        policy,
        authority,
        ApprovalManager("owner"),
        audit,
    )

    registry = ToolRegistry(policy)
    schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    }

    spec = ToolSpec(
        name="workspace_read",
        capability="read",
        description="Read workspace files",
        handler=handler or (
            lambda payload: {"read": payload["path"]}
        ),
        input_schema=schema,
    )
    registry.register(spec)

    dispatcher = ToolDispatcher(ToolExecutor(registry, gate, audit))

    definition = ToolDefinition(
        name="workspace_read",
        description="Read workspace files",
        input_schema=schema,
    )

    context = ExecutionContext(
        trace_id="trace-adapter",
        requester_id="trusted-requester",
        scope=ExecutionScope(
            "project",
            workspace=workspace,
        ),
        deadline=Deadline.after(30),
    )

    call = ToolCall(
        id="call-adapter",
        name="workspace_read",
        arguments={"path": "notes.txt"},
    )

    return (
        DispatcherSecurityPipeline(dispatcher),
        context,
        call,
        (definition,),
    )


def test_adapter_executes_through_dispatcher():
    pipeline, context, call, offered = make_pipeline()

    result = pipeline.execute_once(
        call,
        offered_tools=offered,
        context=context,
        iteration=2,
        call_index=0,
    )

    assert result.status is ToolOutcomeStatus.COMPLETED
    assert result.call_id == call.id
    assert result.tool_name == call.name
    assert result.call_index == 0
    assert result.output == {
        "read": str(Path.cwd().resolve() / "notes.txt")
    }


def test_adapter_uses_requester_and_scope_from_context():
    pipeline, context, call, offered = make_pipeline()

    observed = {}
    original = pipeline.dispatcher.dispatch

    def inspect_dispatch(
        submitted_call,
        *,
        offered_tools,
        requester_id,
        scope,
        approval_id=None,
        agent_id=None,
    ):
        observed["requester_id"] = requester_id
        observed["scope"] = scope
        observed["agent_id"] = agent_id
        return original(
            submitted_call,
            offered_tools=offered_tools,
            requester_id=requester_id,
            scope=scope,
            approval_id=approval_id,
            agent_id=agent_id,
        )

    pipeline.dispatcher.dispatch = inspect_dispatch

    pipeline.execute_once(
        call,
        offered_tools=offered,
        context=context,
        iteration=0,
        call_index=0,
    )

    assert observed["requester_id"] == context.requester_id
    assert observed["scope"] is context.scope
    assert observed["agent_id"] == context.agent_id


def test_adapter_preserves_dispatch_denial():
    pipeline, context, call, offered = make_pipeline()

    result = pipeline.execute_once(
        call,
        offered_tools=(),
        context=context,
        iteration=0,
        call_index=0,
    )

    assert result.status is ToolOutcomeStatus.DENIED
    assert result.reason_code == "tool_dispatch_denied"


def test_handler_exception_becomes_outcome_unknown():
    def fail(_payload):
        raise RuntimeError("uncertain side effect")

    pipeline, context, call, offered = make_pipeline(handler=fail)

    result = pipeline.execute_once(
        call,
        offered_tools=offered,
        context=context,
        iteration=0,
        call_index=0,
    )

    assert result.status is ToolOutcomeStatus.OUTCOME_UNKNOWN
    assert result.reason_code == "handler_execution_uncertain"
    assert "RuntimeError" in result.error


@pytest.mark.parametrize(
    ("iteration", "call_index"),
    [
        (-1, 0),
        (0, -1),
        (True, 0),
        (0, True),
    ],
)
def test_adapter_rejects_invalid_execution_metadata(
    iteration,
    call_index,
):
    pipeline, context, call, offered = make_pipeline()

    with pytest.raises((TypeError, ValueError)):
        pipeline.execute_once(
            call,
            offered_tools=offered,
            context=context,
            iteration=iteration,
            call_index=call_index,
        )


def test_adapter_rejects_non_dispatcher():
    with pytest.raises(TypeError, match="ToolDispatcher"):
        DispatcherSecurityPipeline(object())


def make_journal_pipeline(tmp_path, handler=None):
    pipeline, context, call, offered = make_pipeline(handler=handler)
    journal = ExecutionJournal(str(tmp_path / "pipeline-journal.db"))

    journal_pipeline = DispatcherSecurityPipeline(
        pipeline.dispatcher,
        journal=journal,
        owner="pipeline-integration-test-owner",
    )
    return journal_pipeline, context, call, offered, journal


def journal_identity(context, call, iteration=0, call_index=0):
    return ExecutionIdentity.from_tool_call(
        trace_id=context.trace_id,
        iteration=iteration,
        call_index=call_index,
        call=call,
    )


@pytest.mark.parametrize(
    ("state", "reason_code"),
    [
        (ExecutionState.FAILED, "execution_failed"),
        (
            ExecutionState.REJECTED_AFTER_EFFECT,
            "execution_rejected_after_effect",
        ),
    ],
)
def test_journal_pipeline_maps_terminal_failure_states(
    tmp_path,
    state,
    reason_code,
):
    pipeline, context, call, offered, journal = make_journal_pipeline(
        tmp_path
    )

    from types import SimpleNamespace

    record = SimpleNamespace(
        state=state,
        result=None,
        note="Resolved by trusted reconciliation.",
    )

    try:
        result = pipeline._outcome_from_record(call, 0, record)

        assert result.status is ToolOutcomeStatus.FAILED
        assert result.error == "Resolved by trusted reconciliation."
        assert result.reason_code == reason_code
        assert result.output is None
    finally:
        journal.close()


def test_journal_pipeline_persists_successful_execution(tmp_path):
    pipeline, context, call, offered, journal = make_journal_pipeline(
        tmp_path
    )
    identity = journal_identity(context, call)

    try:
        result = pipeline.execute_once(
            call,
            offered_tools=offered,
            context=context,
            iteration=0,
            call_index=0,
        )

        record = journal.get(identity)
        assert result.status is ToolOutcomeStatus.COMPLETED
        assert record.state is ExecutionState.COMPLETED
        assert record.result == result.output
        assert record.completed_at is not None
    finally:
        journal.close()


def test_journal_pipeline_persists_explicit_none_output(tmp_path):
    pipeline, context, call, offered, journal = make_journal_pipeline(
        tmp_path,
        handler=lambda _payload: None,
    )
    identity = journal_identity(context, call)

    try:
        result = pipeline.execute_once(
            call,
            offered_tools=offered,
            context=context,
            iteration=0,
            call_index=0,
        )

        record = journal.get(identity)
        assert result.status is ToolOutcomeStatus.COMPLETED
        assert result.output is None
        assert record.state is ExecutionState.COMPLETED
        assert record.result is None
    finally:
        journal.close()


def test_journal_pipeline_duplicate_claim_does_not_replay_handler(tmp_path):
    calls = []

    def handler(payload):
        calls.append(payload)
        return {"count": len(calls)}

    pipeline, context, call, offered, journal = make_journal_pipeline(
        tmp_path,
        handler=handler,
    )
    identity = journal_identity(context, call)

    try:
        first = pipeline.execute_once(
            call,
            offered_tools=offered,
            context=context,
            iteration=0,
            call_index=0,
        )
        second = pipeline.execute_once(
            call,
            offered_tools=offered,
            context=context,
            iteration=0,
            call_index=0,
        )

        assert first.status is ToolOutcomeStatus.COMPLETED
        assert second.status is ToolOutcomeStatus.DENIED
        assert second.reason_code == "duplicate_execution_claim"
        assert len(calls) == 1
        assert journal.get(identity).state is ExecutionState.COMPLETED
    finally:
        journal.close()


def test_journal_pipeline_records_security_denial(tmp_path):
    pipeline, context, call, offered, journal = make_journal_pipeline(
        tmp_path
    )
    identity = journal_identity(context, call)

    try:
        result = pipeline.execute_once(
            call,
            offered_tools=(),
            context=context,
            iteration=0,
            call_index=0,
        )

        record = journal.get(identity)
        assert result.status is ToolOutcomeStatus.DENIED
        assert record.state is ExecutionState.DENIED
        assert record.side_effect_possible is False
    finally:
        journal.close()


def test_journal_pipeline_pre_dispatch_exception_is_denied(tmp_path):
    pipeline, context, call, offered, journal = make_journal_pipeline(
        tmp_path
    )
    identity = journal_identity(context, call)

    def fail_before_dispatch(*_args, **_kwargs):
        raise RuntimeError("failure before dispatch")

    pipeline.dispatcher.dispatch = fail_before_dispatch

    try:
        result = pipeline.execute_once(
            call,
            offered_tools=offered,
            context=context,
            iteration=0,
            call_index=0,
        )

        record = journal.get(identity)
        assert result.status is ToolOutcomeStatus.DENIED
        assert record.state is ExecutionState.DENIED
        assert record.side_effect_possible is False
    finally:
        journal.close()


def test_journal_pipeline_handler_exception_is_outcome_unknown(tmp_path):
    def fail_after_dispatch(_payload):
        raise RuntimeError("handler side effect uncertain")

    pipeline, context, call, offered, journal = make_journal_pipeline(
        tmp_path,
        handler=fail_after_dispatch,
    )
    identity = journal_identity(context, call)

    try:
        result = pipeline.execute_once(
            call,
            offered_tools=offered,
            context=context,
            iteration=0,
            call_index=0,
        )

        record = journal.get(identity)
        assert result.status is ToolOutcomeStatus.OUTCOME_UNKNOWN
        assert record.state is ExecutionState.OUTCOME_UNKNOWN
        assert record.side_effect_possible is True
        assert record.lease_owner is None
    finally:
        journal.close()


def test_journal_pipeline_keeps_completed_after_completion_audit_failure(
    tmp_path,
):
    pipeline, context, call, offered, journal = make_journal_pipeline(
        tmp_path
    )
    identity = journal_identity(context, call)
    original_record = pipeline.dispatcher.audit.record

    def fail_completion_audit(*args, **kwargs):
        event = args[0] if args else kwargs.get("event")
        if event == "tool_execution_completed":
            raise RuntimeError("completion audit unavailable")
        return original_record(*args, **kwargs)

    pipeline.dispatcher.audit.record = fail_completion_audit

    try:
        result = pipeline.execute_once(
            call,
            offered_tools=offered,
            context=context,
            iteration=0,
            call_index=0,
        )

        record = journal.get(identity)
        assert result.status is ToolOutcomeStatus.COMPLETED
        assert record.state is ExecutionState.COMPLETED
        assert record.result == result.output
        assert record.completed_at is not None
    finally:
        journal.close()

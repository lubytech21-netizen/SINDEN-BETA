"""Canonical context contract v1 (CTX-01).

Data model and validation only. Nothing here is wired into the runtime path;
see docs/architecture/CTX-01-canonical-context-contract.md for the normative
rules and the open decisions that still require owner approval.

The module is deliberately dependency-free (standard library only) so it can
be imported without torch, httpx, or any storage backend.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

CONTRACT_VERSION = "sinden.context/1"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class SegmentKind(str, Enum):
    SYSTEM_INSTRUCTION = "system_instruction"
    USER_INPUT = "user_input"
    CONVERSATION_TURN = "conversation_turn"
    PERSONAL_MEMORY = "personal_memory"
    SHARED_KNOWLEDGE = "shared_knowledge"
    EPISODIC_EVENT = "episodic_event"
    WORKING_STATE = "working_state"
    TOOL_RESULT = "tool_result"


class Trust(str, Enum):
    INSTRUCTION = "instruction"
    REFERENCE = "reference"


class DecisionAction(str, Enum):
    KEEP = "keep"
    DROP = "drop"  # reserved for CTX-02
    SUMMARIZE = "summarize"  # reserved for CTX-02


# Kinds whose segments belong to the authenticated requester.
_OWNER_SCOPED = frozenset({
    SegmentKind.USER_INPUT,
    SegmentKind.CONVERSATION_TURN,
    SegmentKind.PERSONAL_MEMORY,
    SegmentKind.EPISODIC_EVENT,
    SegmentKind.WORKING_STATE,
    SegmentKind.TOOL_RESULT,
})

# Kinds that must never carry an owner.
_OWNERLESS = frozenset({
    SegmentKind.SYSTEM_INSTRUCTION,
    SegmentKind.SHARED_KNOWLEDGE,
})

_ALLOWED_TURN_ROLES = frozenset({"user", "assistant"})


def sha256_text(content: str) -> str:
    """SHA-256 hex digest of the UTF-8 encoding of ``content``."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _freeze_provenance(value: Any) -> Mapping[str, Any]:
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise TypeError("provenance must be a mapping.")

    frozen: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError("provenance keys must be non-empty strings.")
        if item is None or isinstance(item, (str, bool, int)):
            frozen[key] = item
        elif isinstance(item, float) and math.isfinite(item):
            frozen[key] = item
        else:
            raise ValueError(
                f"provenance value for '{key}' must be a flat JSON scalar."
            )
    return MappingProxyType(frozen)


@dataclass(frozen=True)
class ContextSegment:
    """One item of context. Trust is derived from the kind, never supplied."""

    segment_id: str
    kind: SegmentKind
    content: str
    role: str | None = None
    owner_id: str | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)
    content_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_text("segment_id", self.segment_id)

        if not isinstance(self.kind, SegmentKind):
            raise TypeError("kind must be a SegmentKind.")

        _require_text("content", self.content)

        # Role rules.
        if self.kind is SegmentKind.CONVERSATION_TURN:
            if self.role not in _ALLOWED_TURN_ROLES:
                raise ValueError(
                    "conversation_turn role must be 'user' or 'assistant'."
                )
        elif self.role is not None:
            raise ValueError(
                f"role is only valid for conversation_turn, not {self.kind.value}."
            )

        # Ownership rules.
        if self.kind in _OWNER_SCOPED:
            _require_text("owner_id", self.owner_id)
        elif self.kind in _OWNERLESS and self.owner_id is not None:
            raise ValueError(f"{self.kind.value} must not have an owner_id.")

        object.__setattr__(
            self, "provenance", _freeze_provenance(self.provenance)
        )

        # Integrity rules.
        if self.content_sha256 is not None:
            if (
                not isinstance(self.content_sha256, str)
                or not _SHA256_RE.match(self.content_sha256)
            ):
                raise ValueError("content_sha256 must be 64 lowercase hex chars.")
            if self.content_sha256 != sha256_text(self.content):
                raise ValueError("content_sha256 does not match content.")

        if self.kind is SegmentKind.SHARED_KNOWLEDGE:
            if self.content_sha256 is None:
                raise ValueError("shared_knowledge requires content_sha256.")
            source = self.provenance.get("source")
            if not isinstance(source, str) or not source.strip():
                raise ValueError(
                    "shared_knowledge requires provenance['source']."
                )

    @property
    def trust(self) -> Trust:
        if self.kind in (SegmentKind.SYSTEM_INSTRUCTION, SegmentKind.USER_INPUT):
            return Trust.INSTRUCTION
        if self.kind is SegmentKind.CONVERSATION_TURN:
            return Trust.INSTRUCTION if self.role == "user" else Trust.REFERENCE
        return Trust.REFERENCE

    @property
    def may_render_in_system_role(self) -> bool:
        return self.kind is SegmentKind.SYSTEM_INSTRUCTION

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "kind": self.kind.value,
            "content": self.content,
            "role": self.role,
            "owner_id": self.owner_id,
            "provenance": dict(self.provenance),
            "content_sha256": self.content_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ContextSegment":
        if not isinstance(data, Mapping):
            raise TypeError("segment must be a mapping.")
        allowed = {
            "segment_id", "kind", "content", "role",
            "owner_id", "provenance", "content_sha256",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown segment fields: {sorted(unknown)}")
        try:
            kind = SegmentKind(data["kind"])
        except (KeyError, ValueError) as exc:
            raise ValueError("segment has a missing or unknown kind.") from exc
        return cls(
            segment_id=data.get("segment_id"),
            kind=kind,
            content=data.get("content"),
            role=data.get("role"),
            owner_id=data.get("owner_id"),
            provenance=data.get("provenance") or {},
            content_sha256=data.get("content_sha256"),
        )


@dataclass(frozen=True)
class ContextDecision:
    """Record of what a transformation did to one segment.

    v1 is lossless, so only ``keep`` is accepted. ``drop`` and ``summarize``
    are reserved for CTX-02 and rejected until it is approved.
    """

    segment_id: str
    action: DecisionAction = DecisionAction.KEEP
    reason: str = ""

    def __post_init__(self) -> None:
        _require_text("segment_id", self.segment_id)
        if not isinstance(self.action, DecisionAction):
            raise TypeError("action must be a DecisionAction.")
        if self.action is not DecisionAction.KEEP:
            raise ValueError(
                "Only 'keep' is valid in contract v1; lossy decisions "
                "require CTX-02."
            )
        if not isinstance(self.reason, str):
            raise TypeError("reason must be a string.")


@dataclass(frozen=True)
class ContextBundle:
    """Ordered, immutable context for exactly one model call."""

    session_id: str
    requester_id: str
    segments: tuple[ContextSegment, ...]
    decisions: tuple[ContextDecision, ...] = ()
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CONTRACT_VERSION:
            raise ValueError(
                f"Unsupported contract_version: {self.contract_version!r}."
            )
        _require_text("session_id", self.session_id)
        _require_text("requester_id", self.requester_id)

        segments = tuple(self.segments)
        decisions = tuple(self.decisions)

        if not segments:
            raise ValueError("A bundle must contain at least one segment.")
        if any(not isinstance(s, ContextSegment) for s in segments):
            raise TypeError("Every segment must be a ContextSegment.")
        if any(not isinstance(d, ContextDecision) for d in decisions):
            raise TypeError("Every decision must be a ContextDecision.")

        ids = [s.segment_id for s in segments]
        if len(ids) != len(set(ids)):
            raise ValueError("segment_id values must be unique.")

        for segment in segments:
            if (
                segment.kind in _OWNER_SCOPED
                and segment.owner_id != self.requester_id
            ):
                raise ValueError(
                    f"Segment '{segment.segment_id}' belongs to a different "
                    "owner than the requester."
                )

        system_positions = [
            i for i, s in enumerate(segments)
            if s.kind is SegmentKind.SYSTEM_INSTRUCTION
        ]
        if len(system_positions) > 1:
            raise ValueError("At most one system_instruction is allowed.")
        if system_positions and system_positions[0] != 0:
            raise ValueError("system_instruction must be the first segment.")

        user_inputs = [
            i for i, s in enumerate(segments)
            if s.kind is SegmentKind.USER_INPUT
        ]
        if len(user_inputs) != 1:
            raise ValueError("Exactly one user_input segment is required.")
        if user_inputs[0] != len(segments) - 1:
            raise ValueError("user_input must be the last segment.")

        decided = [d.segment_id for d in decisions]
        if len(decided) != len(set(decided)):
            raise ValueError("At most one decision per segment is allowed.")
        unknown = set(decided) - set(ids)
        if unknown:
            raise ValueError(
                f"Decisions reference unknown segments: {sorted(unknown)}"
            )

        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "decisions", decisions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "session_id": self.session_id,
            "requester_id": self.requester_id,
            "segments": [s.to_dict() for s in self.segments],
            "decisions": [
                {
                    "segment_id": d.segment_id,
                    "action": d.action.value,
                    "reason": d.reason,
                }
                for d in self.decisions
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ContextBundle":
        if not isinstance(data, Mapping):
            raise TypeError("bundle must be a mapping.")
        allowed = {
            "contract_version", "session_id", "requester_id",
            "segments", "decisions",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown bundle fields: {sorted(unknown)}")

        raw_segments = data.get("segments")
        if not isinstance(raw_segments, (list, tuple)):
            raise TypeError("segments must be a list.")
        raw_decisions = data.get("decisions") or []
        if not isinstance(raw_decisions, (list, tuple)):
            raise TypeError("decisions must be a list.")

        decisions = []
        for item in raw_decisions:
            if not isinstance(item, Mapping):
                raise TypeError("decision must be a mapping.")
            try:
                action = DecisionAction(item.get("action"))
            except ValueError as exc:
                raise ValueError("decision has an unknown action.") from exc
            decisions.append(
                ContextDecision(
                    segment_id=item.get("segment_id"),
                    action=action,
                    reason=item.get("reason", ""),
                )
            )

        return cls(
            contract_version=data.get("contract_version", ""),
            session_id=data.get("session_id"),
            requester_id=data.get("requester_id"),
            segments=tuple(ContextSegment.from_dict(s) for s in raw_segments),
            decisions=tuple(decisions),
        )


def assert_lossless(original: ContextBundle, transformed: ContextBundle) -> None:
    """Raise if ``transformed`` is not an identical, in-order copy.

    This is the executable form of contract section 3.3 for v1. Both Python
    and Rust engines are expected to satisfy it.
    """
    if not isinstance(original, ContextBundle) or not isinstance(
        transformed, ContextBundle
    ):
        raise TypeError("Both arguments must be ContextBundle instances.")

    if (
        original.session_id != transformed.session_id
        or original.requester_id != transformed.requester_id
    ):
        raise ValueError("Transformation changed the bundle identity.")

    if original.segments != transformed.segments:
        raise ValueError("Transformation violated the lossless contract.")

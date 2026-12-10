"""Canonical context contract (CTX-01). Not wired into the runtime path."""

from .contract import (
    CONTRACT_VERSION,
    ContextBundle,
    ContextDecision,
    ContextSegment,
    DecisionAction,
    SegmentKind,
    Trust,
    assert_lossless,
    sha256_text,
)

__all__ = [
    "CONTRACT_VERSION",
    "ContextBundle",
    "ContextDecision",
    "ContextSegment",
    "DecisionAction",
    "SegmentKind",
    "Trust",
    "assert_lossless",
    "sha256_text",
]

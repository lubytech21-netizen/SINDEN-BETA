"""Deterministic task-result reflection."""

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class ReflectionReport:
    passed: bool
    matched: dict[str, Any]
    missing: tuple[str, ...]
    mismatched: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "matched": dict(self.matched),
            "missing": list(self.missing),
            "mismatched": {
                key: dict(value)
                for key, value in self.mismatched.items()
            },
        }


class ReflectionEngine:
    """Compares expected output fields with actual output fields."""

    def review(
        self,
        expected: Mapping[str, Any],
        actual: Mapping[str, Any],
    ) -> ReflectionReport:
        if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
            raise TypeError("Expected and actual results must be mappings.")

        matched: dict[str, Any] = {}
        missing: list[str] = []
        mismatched: dict[str, dict[str, Any]] = {}

        for key, expected_value in expected.items():
            if key not in actual:
                missing.append(key)
            elif actual[key] == expected_value:
                matched[key] = actual[key]
            else:
                mismatched[key] = {
                    "expected": expected_value,
                    "actual": actual[key],
                }

        return ReflectionReport(
            passed=not missing and not mismatched,
            matched=matched,
            missing=tuple(missing),
            mismatched=mismatched,
        )

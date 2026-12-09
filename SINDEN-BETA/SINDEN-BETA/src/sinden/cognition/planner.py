"""Structured planning with injected policy and authority."""

from dataclasses import dataclass
from typing import Any, Protocol


class Authority(Protocol):
    def authorize(self, capability: str, scope: str) -> bool: ...


class Policy(Protocol):
    max_plan_steps: int

    def validate_tool(self, tool_name: str) -> None: ...


@dataclass(frozen=True)
class PlanStep:
    step_id: int
    action: str
    description: str


@dataclass(frozen=True)
class ExecutionPlan:
    agent: str
    goal: str
    scope: str
    steps: tuple[PlanStep, ...]
    authorization: dict[str, bool]
    denied_capabilities: tuple[str, ...]
    execution: str = "not_started"

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "goal": self.goal,
            "scope": self.scope,
            "steps": [
                {
                    "step": step.step_id,
                    "action": step.action,
                    "description": step.description,
                }
                for step in self.steps
            ],
            "authorization": dict(self.authorization),
            "denied_capabilities": list(self.denied_capabilities),
            "execution": self.execution,
        }


class Planner:
    """Creates plans without depending on a particular LLM provider.

    Requested capabilities are denied unless both policy validation
    and owner authority authorization succeed.
    """

    def __init__(
        self,
        policy: Policy | None = None,
        authority: Authority | None = None,
    ) -> None:
        self.policy = policy
        self.authority = authority

    def plan(
        self,
        goal: str,
        required_capabilities: list[str] | None = None,
        scope: str = "project",
    ) -> ExecutionPlan:
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("Goal must be a non-empty string.")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("Scope must be a non-empty string.")

        goal = goal.strip()
        scope = scope.strip()
        capabilities = list(dict.fromkeys(required_capabilities or []))

        if any(not isinstance(cap, str) or not cap.strip() for cap in capabilities):
            raise ValueError("Capabilities must be non-empty strings.")

        steps = (
            PlanStep(1, "analyze_objective", "Analyze the requested objective."),
            PlanStep(2, "identify_resources", "Identify required information and resources."),
            PlanStep(3, "prepare_execution_plan", "Prepare an execution sequence."),
            PlanStep(4, "evaluate_result", "Evaluate the result against the objective."),
        )

        max_steps = getattr(self.policy, "max_plan_steps", 32)
        if len(steps) > max_steps or len(capabilities) > max_steps:
            raise ValueError("Plan exceeds the configured step limit.")

        authorization: dict[str, bool] = {}

        for capability in capabilities:
            allowed_by_policy = False

            if self.policy is not None:
                try:
                    self.policy.validate_tool(capability)
                    allowed_by_policy = True
                except PermissionError:
                    allowed_by_policy = False

            allowed_by_owner = (
                allowed_by_policy
                and self.authority is not None
                and self.authority.authorize(capability, scope)
            )
            authorization[capability] = bool(allowed_by_owner)

        denied = tuple(
            capability
            for capability, allowed in authorization.items()
            if not allowed
        )

        return ExecutionPlan(
            agent="SINDEN",
            goal=goal,
            scope=scope,
            steps=steps,
            authorization=authorization,
            denied_capabilities=denied,
        )

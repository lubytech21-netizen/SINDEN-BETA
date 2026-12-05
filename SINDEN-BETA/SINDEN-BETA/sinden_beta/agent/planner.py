from .policy import AgentPolicy
from .authority import OwnerAuthority


class SindenPlanner:
    """Plans autonomous tasks with policy and owner authorization."""

    def __init__(
        self,
        policy: AgentPolicy | None = None,
        authority: OwnerAuthority | None = None,
    ):
        self.policy = policy or AgentPolicy()
        self.authority = authority

    def plan(
        self,
        goal: str,
        required_capabilities: list[str] | None = None,
        scope: str = "project",
    ) -> dict:
        goal = goal.strip()

        if not goal:
            raise ValueError("Goal must not be empty.")

        capabilities = required_capabilities or []

        if len(capabilities) > self.policy.max_plan_steps:
            raise ValueError("Too many requested capabilities.")

        authorization = {}

        for capability in capabilities:
            if self.authority is None:
                authorization[capability] = False
            else:
                authorization[capability] = self.authority.authorize(
                    capability,
                    scope,
                )

        denied = [
            name for name, allowed in authorization.items()
            if not allowed
        ]

        return {
            "agent": "SINDEN-BETA",
            "goal": goal,
            "mode": "owner_authorized_autonomous",
            "steps": [
                {"step": 1, "action": "analyze_objective"},
                {"step": 2, "action": "identify_resources"},
                {"step": 3, "action": "prepare_execution_plan"},
                {"step": 4, "action": "evaluate_result"},
            ],
            "authorization": authorization,
            "denied_capabilities": denied,
            "execution": "not_started",
        }

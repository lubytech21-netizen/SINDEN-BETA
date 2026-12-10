import pytest

from sinden.kernel.budget import BudgetExceeded, BudgetLimits, BudgetTracker


def test_step_budget():
    tracker = BudgetTracker(BudgetLimits(max_steps=1))
    tracker.consume_step()
    with pytest.raises(BudgetExceeded):
        tracker.consume_step()


def test_token_budget():
    tracker = BudgetTracker(BudgetLimits(max_tokens=10))
    tracker.consume_tokens(8)
    with pytest.raises(BudgetExceeded):
        tracker.consume_tokens(3)


def test_negative_token_usage_is_rejected():
    tracker = BudgetTracker()
    with pytest.raises(ValueError):
        tracker.consume_tokens(-1)

"""Monotonicity on the example scenarios: a better expert never gets a lower consequent or a lower weight."""

from __future__ import annotations

from cpweights.model import Model, load_model
from cpweights.monotone import degree_violations, profile_violations, score_violations


def test_rule_base_monotone() -> None:
    """The rule base and its membership functions give no lower consequent and no lower degree for a better score."""
    # Shared rule base, without experts
    model: Model = load_model("examples/rulebase.json")
    # Both checks find nothing
    assert profile_violations(model) + degree_violations(model) == []


def test_weights_monotone() -> None:
    """Raising one score of one expert never lowers its product value or its coherent bounds, in every scenario."""
    # Every scenario: the rule base is shared, the experts differ
    for name in ("ai_only", "human_only", "hybrid"):
        # Load the scenario as shipped, and check that no weight falls
        assert score_violations(load_model(f"examples/{name}.json")) == [], name

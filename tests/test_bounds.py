"""The exact coherent bounds contain the product value, since independent events are one admissible joint law."""

from __future__ import annotations

from functools import partial

import numpy as np

from cpweights.logic import Event, Node, union
from cpweights.method import Engine
from cpweights.model import TYPE_VAR, Model, load_model
from cpweights.probability import coherent, independent


def _degrees(M: np.ndarray, column: dict[Event, int], ev: Event) -> np.ndarray:
    """Degrees of one event for every expert."""
    # Column of the membership matrix for event ev: one degree per expert
    return M[:, column[ev]]


def test_bounds_contain_product() -> None:
    """Random degrees, every label, with and without partition: lo <= product <= hi (free groups that fit in memory)."""
    # Seeded generator, so the random perturbations are the same on every run
    rng: np.random.Generator = np.random.default_rng(1)
    # Check the bounds with exclusive terms and with free terms
    for partition in (True, False):
        # Load the human-only scenario with or without the partition assumption
        model: Model = load_model("examples/human_only.json", partition=partition)
        # Engine that finds the rules sharing an output label
        engine: Engine = Engine(model)
        # Mask of the perturbed degrees: the crisp expert-type events are not perturbed
        free: np.ndarray = np.array([var != TYPE_VAR for var, _ in model.events])
        # Rule groups to test: one per output label
        groups: list[tuple[int, ...]] = [engine.group([lab]) for lab in model.labels]
        # Two random perturbations of the membership matrix
        for _ in range(2):
            # Uniform noise in [-0.4, 0.4], then back to [0, 1] and to sum 1 on partitioned variables
            M: np.ndarray = model.project(model.matrix + rng.uniform(-0.4, 0.4, model.matrix.shape) * free)
            # Degrees of an event for every expert, read from the perturbed matrix
            degree = partial(_degrees, M, model.column)
            # Skip empty groups (no rule with that label), then test each group
            for group in filter(None, groups):
                # Union of the antecedents of the rules in the group (A_lambda)
                node: Node = union(model.rules[r]["antecedent"] for r in group)
                # Exact coherent interval of every expert
                try:
                    # Linear programs over the atoms of the group
                    lo, hi = coherent(node, degree, model.partitions)
                # With free events a group can have too many atoms to list (max_atoms of defaults.json)
                except ValueError:
                    # Only free events may be too many; with exclusive terms the error is a real failure
                    assert not partition
                    # Go on with the next group
                    continue
                # Probability under independent events, a single admissible joint distribution
                p: np.ndarray = independent(node, degree, model.partitions)
                # The independent value must lie inside the interval, up to the solver tolerance
                assert np.all(lo - 1e-9 <= p) and np.all(p <= hi + 1e-9)


def test_expected_output_contains_product() -> None:
    """Expected output with the term centroids: the product value lies in the coherent interval of every expert."""
    # Check every scenario of the case study, with exclusive terms
    for name in ("ai_only", "human_only", "hybrid"):
        # Load the scenario as shipped
        model: Model = load_model(f"examples/{name}.json")
        # Engine that groups the rules by output term
        engine: Engine = Engine(model)
        # Coherent interval of G_i from one LP per end, with the centroids as values of the terms
        lo, hi = engine.expected(model.matrix, "coherent-pessimistic", model.centroids)
        # Exact G_i under independent events
        mid: np.ndarray = engine.expected(model.matrix, "product", model.centroids)[0]
        # Inside the interval up to the solver tolerance
        assert np.all(lo - 1e-9 <= mid) and np.all(mid <= hi + 1e-9), (name, lo, mid, hi)

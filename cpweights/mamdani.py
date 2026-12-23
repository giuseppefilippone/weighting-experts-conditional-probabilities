"""Classic Mamdani benchmark: min/max connectives, min implication, max aggregation, centroid."""

from __future__ import annotations

import numpy as np
import skfuzzy as fuzz

from .model import Model, membership


def mamdani(model: Model, M: np.ndarray | None = None) -> np.ndarray:
    """Crisp Mamdani output of every expert on the output universe.

    All rules are used; the priors play no role.

    >>> from cpweights.model import load_model
    >>> mamdani(load_model("examples/human_only.json")).round(3).tolist()  # experts B1-B4
    [0.621, 0.655, 0.634, 0.395]

    :param model: model with rules and output-label membership functions
    :param M: membership matrix (defaults to the model's)
    :returns: (n,) centroids, 0 for an expert that fires no rule
    """
    # Output universe: the grid of points on which the output sets are sampled and the centroid is taken
    y = model.universe
    # Curve of each rule's output label over the universe, stacked into an (R, Y) array
    consequents = np.array([membership(y, model.labels[r["label"]], model.label_sigma) for r in model.rules])
    # Min implication of each rule, then max aggregation over rules: (n, Y)
    output = np.minimum(model.firing(M)[:, :, None], consequents[None]).max(axis=1)
    # Centroid defuzzification (skfuzzy rejects an empty output set: those experts get 0)
    return np.array([fuzz.defuzz(y, out, "centroid") if out.any() else 0.0 for out in output])


def mamdani_weights(y: np.ndarray) -> np.ndarray:
    """Weights of the Mamdani benchmark: crisp outputs normalised to sum 1.

    >>> mamdani_weights(np.array([0.6, 0.2])).round(3).tolist(), mamdani_weights(np.zeros(2)).tolist()
    ([0.75, 0.25], [0.5, 0.5])

    :param y: crisp outputs of :func:`mamdani`
    :returns: one weight per expert, uniform when no rule fires for anyone
    """
    # Normalise the crisp outputs to sum 1, or use uniform weights when no rule fires for anyone
    return y / y.sum() if y.sum() > 0 else np.full(len(y), 1 / len(y))

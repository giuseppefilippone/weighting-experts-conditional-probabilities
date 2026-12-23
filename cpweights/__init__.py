"""Conditional-probability weighting of human and artificial experts.

Implements the expert-weighting method of Castronovo, Filippone, La Rosa and Tabacchi,
"Conditional Probability and Fuzzy Logic Operations for Weighting Experts" (draft, 2026),
with a classic Mamdani benchmark and a sensitivity analysis.
"""

from __future__ import annotations

from .mamdani import mamdani
from .method import METHODS, Engine, Method, Result, evaluate
from .model import Model, load_model

__all__: list[str] = ["METHODS", "Engine", "Method", "Model", "Result", "evaluate", "load_model", "mamdani"]

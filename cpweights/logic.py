"""Fuzzy rules: parsing of ``IF ... THEN ...`` rules and evaluation of their antecedents.

An antecedent is a Boolean combination of *property events* ``variable is term``
(e.g. ``reliability is high``) joined by ``and``, ``or``, ``not`` and parentheses.
It is parsed with :mod:`ast` into a small tuple tree, which can then be evaluated
under different semantics (fuzzy connectives, Boolean truth tables, ...).
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple, TypeAlias, TypedDict

import numpy as np

# A property event ``(variable, term)``, i.e. :math:`F_j`.
Event: TypeAlias = tuple[str, str]

# Antecedent tree: ``("ev", Event)``, ``("not", Node)`` or ``("and" | "or", tuple[Node, ...])``.
Node: TypeAlias = tuple[str, Any]

# Grammar of a rule: ``IF <antecedent> THEN [<variable> is] <label>``, case-insensitive keywords.
_RULE: re.Pattern[str] = re.compile(
    r"""
    ^\s* IF \s+                 # keyword IF, leading spaces allowed
    (?P<antecedent> .+? )       # antecedent, shortest match (may span lines)
    \s+ THEN \s+                # keyword THEN
    (?: \w+ \s+ is \s+ )?       # optional output variable, e.g. "weight is"
    (?P<label> \w+ )            # output label, e.g. VeryHigh
    \s*$                        # trailing spaces only
""",
    re.I | re.S | re.X,
)


class Rule(TypedDict):
    """A fuzzy rule ``IF A_r THEN Y is B_lambda(r)``."""

    text: str
    antecedent: Node
    label: str


def parse_rule(text: str) -> Rule:
    """Build a rule from ``"IF <antecedent> THEN [<output> is] <label>"``.

    >>> rule = parse_rule("IF relevance is high and reliability is not low THEN weight is High")
    >>> rule["antecedent"], rule["label"]
    (('and', (('ev', ('relevance', 'high')), ('not', ('ev', ('reliability', 'low'))))), 'High')

    :param text: rule text, e.g. ``"IF relevance is high and not consistency is low THEN weight is High"``
    :returns: the parsed rule
    :raises ValueError: if the text does not follow the rule grammar
    """
    # Match the whole text against the IF ... THEN ... grammar; match is None if the text does not fit
    match = _RULE.match(text)
    # Reject malformed rules before reading their parts
    if not match:
        # Stop with an error that quotes the offending rule
        raise ValueError(f"Malformed rule: {text!r}")
    # Build the rule from the normalised text, the parsed antecedent tree and the output label
    return Rule(
        text=" ".join(text.split()),
        antecedent=parse_antecedent(match["antecedent"]),
        label=match["label"],
    )


def parse_antecedent(text: str) -> Node:
    """Parse an antecedent made of ``variable is term`` atoms, ``and``, ``or``, ``not`` and parentheses.

    >>> parse_antecedent("relevance is high or not reliability is low")
    ('or', (('ev', ('relevance', 'high')), ('not', ('ev', ('reliability', 'low')))))

    :param text: antecedent text
    :returns: the antecedent tree
    :raises ValueError: on unsupported syntax
    """
    # Join the text into one line (ast rejects indented breaks), parse it as an expression, convert its body
    return _to_node(ast.parse(" ".join(text.split()), mode="eval").body)


def _to_node(node: ast.AST) -> Node:
    """Convert a Python expression tree into an antecedent tree.

    >>> _to_node(ast.parse("relevance is not low", mode="eval").body)
    ('not', ('ev', ('relevance', 'low')))

    :param node: node produced by :func:`ast.parse`
    :returns: the corresponding antecedent tree
    :raises ValueError: on unsupported syntax
    """
    # Dispatch on the shape of the expression node (and, or, not, is, is not)
    match node:
        # Pattern a and b ...: a conjunction of operands
        case ast.BoolOp(op=ast.And(), values=values):
            # Convert every operand recursively and wrap them in an 'and' node
            return ("and", tuple(map(_to_node, values)))
        # Pattern a or b ...: a disjunction of operands
        case ast.BoolOp(op=ast.Or(), values=values):
            # Convert every operand recursively and wrap them in an 'or' node
            return ("or", tuple(map(_to_node, values)))
        # Pattern not a: a negation of one operand
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            # Convert the single operand recursively and wrap it in a 'not' node
            return ("not", _to_node(operand))
        # Pattern variable is term: a property event
        case ast.Compare(left=ast.Name(id=var), ops=[ast.Is()], comparators=[ast.Name(id=term)]):
            # Return the event node, stored as the pair (variable, term)
            return ("ev", (var, term))
        # Pattern variable is not term: the negation of a property event
        case ast.Compare(left=ast.Name(id=var), ops=[ast.IsNot()], comparators=[ast.Name(id=term)]):
            # Return the negated event node
            return ("not", ("ev", (var, term)))
    # No pattern matched: the antecedent uses syntax outside the rule grammar, so report it
    raise ValueError(f"Unsupported antecedent syntax: {ast.unparse(node)!r}")


def events(node: Node) -> set[Event]:
    """Collect the property events of an antecedent, each once and without the logical structure.

    >>> sorted(events(parse_antecedent("relevance is high and not (reliability is low or relevance is high)")))
    [('relevance', 'high'), ('reliability', 'low')]

    :param node: antecedent tree
    :returns: the set of events appearing in it
    """
    # Split the node into its tag ('ev', 'not', 'and' or 'or') and its argument
    tag, arg = node
    # A leaf gives its event, a negation recurses into its child, a connective unions its children's events
    return {arg} if tag == "ev" else events(arg) if tag == "not" else set().union(*map(events, arg))


def union(nodes: Iterable[Node]) -> Node:
    """Disjunction of several antecedents, e.g. :math:`A_\\lambda`.

    >>> union([parse_antecedent("relevance is high"), parse_antecedent("reliability is high")])
    ('or', (('ev', ('relevance', 'high')), ('ev', ('reliability', 'high'))))

    :param nodes: antecedent trees
    :returns: their union
    """
    # Wrap the antecedents in an 'or' node: the union A_lambda, without simplification
    return ("or", tuple(nodes))


def resolve(rules: Iterable[Rule], default: str, order: Iterable[str]) -> tuple[Rule, ...]:
    """Disjoint rules of an order-independent rule base with vetoes, positive rules and a default consequent.

    A rule whose label is below ``default`` is a veto, one above it is a positive rule. The consequent of a profile
    is ``min(lowest veto that holds, max(default, highest positive rule that holds))``, which does not depend on the
    order of the rules. Each rule is rewritten so that it holds exactly when its label is that consequent, and a
    default rule is added, so the antecedents of different labels are disjoint.

    >>> rules = [parse_rule("IF a is low THEN y is Low"), parse_rule("IF b is high THEN y is High")]
    >>> [(r["label"], r["antecedent"][0]) for r in resolve(rules, "Medium", ["Low", "Medium", "High"])]
    [('Low', 'and'), ('High', 'and'), ('Medium', 'and')]

    :param rules: parsed rules
    :param default: consequent when no veto and no positive rule holds
    :param order: output labels from the lowest to the highest
    :returns: the rewritten rules followed by the default rule
    :raises ValueError: if a rule concludes the default label
    """
    # Rank of each output label, lowest first
    rank: dict[str, int] = {label: k for k, label in enumerate(order)}
    # Keep the rules as a list, since they are read several times
    rules = list(rules)
    # A rule with the default label would be neither a veto nor a positive rule
    if any(rank[r["label"]] == rank[default] for r in rules):
        raise ValueError(f"no rule may conclude the default label {default!r}")
    # Vetoes: label below the default
    vetoes: list[Rule] = [r for r in rules if rank[r["label"]] < rank[default]]
    # Positive rules: label above the default
    positives: list[Rule] = [r for r in rules if rank[r["label"]] > rank[default]]

    def fails(nodes: list[Node]) -> list[Node]:
        """Condition that none of the antecedents holds, or no condition when there are none."""
        # An empty union never holds, so its failure needs no condition
        return [("not", union(nodes))] if nodes else []

    def stronger(group: list[Rule], rule: Rule, sign: int) -> list[Node]:
        """Antecedents of the rules of the group whose label lies beyond the label of ``rule`` in direction ``sign``."""
        # sign -1: more severe veto; sign +1: higher positive rule
        return [r["antecedent"] for r in group if sign * (rank[r["label"]] - rank[rule["label"]]) > 0]

    # Conditions that no veto holds
    clear: list[Node] = fails([r["antecedent"] for r in vetoes])
    # A veto decides when no more severe veto holds
    out: list[Rule] = [
        Rule(text=r["text"], antecedent=("and", (r["antecedent"], *fails(stronger(vetoes, r, -1)))), label=r["label"])
        for r in vetoes
    ]
    # A positive rule decides when no veto holds and no higher positive rule holds
    out += [
        Rule(
            text=r["text"],
            antecedent=("and", (r["antecedent"], *clear, *fails(stronger(positives, r, 1)))),
            label=r["label"],
        )
        for r in positives
    ]
    # The default decides when no veto and no positive rule holds
    rest: Node = ("and", (*clear, *fails([r["antecedent"] for r in positives])))
    # Default rule, with its own text for tables and reports
    out.append(Rule(text=f"OTHERWISE {default}", antecedent=rest, label=default))
    # Rewritten rules followed by the default rule
    return tuple(out)


class Semantics(NamedTuple):
    """Connectives used to evaluate an antecedent.

    >>> float(ZADEH.conj([0.8, 0.3])), float(ZADEH.disj([0.8, 0.3])), round(ZADEH.neg(0.3), 3)
    (0.3, 0.8, 0.7)
    """

    conj: Callable[[list[Any]], Any]
    disj: Callable[[list[Any]], Any]
    neg: Callable[[Any], Any]


# Standard fuzzy connectives: minimum t-norm, maximum t-conorm, complement ``1 - x``.
ZADEH: Semantics = Semantics(np.minimum.reduce, np.maximum.reduce, lambda x: 1.0 - x)

# Classical connectives, used to build truth tables over the atoms.
BOOLEAN: Semantics = Semantics(np.logical_and.reduce, np.logical_or.reduce, np.logical_not)


def fold(node: Node, leaf: Callable[[Event], Any], sem: Semantics, sum_terms: bool = False) -> Any:
    """Evaluate an antecedent bottom-up.

    >>> degrees = {("precision", "high"): 0.8, ("robustness", "low"): 0.3}
    >>> float(fold(parse_antecedent("precision is high and robustness is low"), degrees.get, ZADEH))
    0.3
    >>> high = parse_antecedent("reliability is high or reliability is veryhigh")
    >>> degrees = {("reliability", "high"): 0.5, ("reliability", "veryhigh"): 0.25}
    >>> float(fold(high, degrees.get, ZADEH)), float(fold(high, degrees.get, ZADEH, sum_terms=True))
    (0.5, 0.75)

    :param node: antecedent tree
    :param leaf: value of a single event (a membership degree, a vector over experts, a truth column, ...)
    :param sem: connectives to apply
    :param sum_terms: add the values of a disjunction of terms of one variable, such as ``at least High``, instead of
        applying ``sem.disj``; the sum is the probability of the condition when the terms are exclusive
    :returns: the value of the whole antecedent
    """
    # Split the node into its tag and its argument
    tag, arg = node
    # Leaf: a property event, whose value the leaf callback supplies (degree, expert vector or truth column)
    if tag == "ev":
        # Return the value of the event as given by the callback
        return leaf(arg)
    # Negation node: its single child is folded recursively below
    if tag == "not":
        # Apply the complement of the semantics to the child's value (e.g. 1 - x under ZADEH)
        return sem.neg(fold(arg, leaf, sem, sum_terms))
    # Evaluate each operand of the and / or node
    parts = [fold(child, leaf, sem, sum_terms) for child in arg]
    # Threshold condition: an or whose operands are all terms of the same variable
    if sum_terms and tag == "or" and all(t == "ev" for t, _ in arg) and len({e[0] for _, e in arg}) == 1:
        # Add the degrees of the exclusive terms, capped at 1 against rounding
        return np.minimum(1.0, sum(parts))
    # Combine the operand values with the conjunction (and) or disjunction (or) of the semantics, e.g. min or max
    return sem.conj(parts) if tag == "and" else sem.disj(parts)

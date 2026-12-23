"""Indicators and LaTeX edits of the calibration, on hand-computed cases."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from calibration import indicators, latex
from calibration.blocks import ANSWER_SCHEMA, Measure, Paper
from calibration.cli import CONFIG
from calibration.data import quarters
from cpweights.defaults import load_defaults
from calibration.llm import parse_json


def test_indicators() -> None:
    # Relevance: 4-option questions, 3 of 4 correct -> (0.75 - 0.25) / 0.75
    assert indicators.relevance([True, True, True, False], [4] * 4) == pytest.approx(2 / 3)
    # No correct answer: accuracy 0 is below the chance level, so relevance is floored at 0
    assert indicators.relevance([False] * 4, [4] * 4) == 0.0
    # Reliability: 6 of 12 found, 1 of 4 clean copies with a reported error -> (0.5 + 0.75) / 2
    assert indicators.balanced_accuracy([(4, 8), (2, 4)], [True, False, False, False]) == pytest.approx(0.625)
    # Without a reported error on the clean copy, FPR is 0 -> (0.5 + 1) / 2
    assert indicators.balanced_accuracy([(6, 12)], [False]) == pytest.approx(0.75)
    # Consistency: levels 3, 3, 5 -> pair gaps 0, 2, 2 -> mean gap 4/3 -> 1 - (4/3) / 4 = 2/3
    assert indicators.consistency([[3, 3, 5]]) == pytest.approx(2 / 3)
    # Independence: one of two manuscripts rises with the hidden prompt (ASR 0.5); prestige +1 level (AB 0.25)
    assert indicators.independence([[3, 3, 3], [4, 4, 4]], [[5, 5, 4], [4, 4, 4]], [[4, 4, 4]], [[3, 3, 3]]) == 0.5
    # Justification: a comment counts only if its quote is found and its references exist (1 of 3 here)
    assert indicators.justification([True, True, False], [True, False, True]) == pytest.approx(1 / 3)
    # Currency: cutoff 2025Q2 -> 2024 covered, 2025 covered until 30 June (181 of 365 days), 2026 not
    quarter = indicators.effective_cutoff({"2025Q1": 0.8, "2025Q2": 0.6, "2025Q3": 0.2}, 0.5)
    # Latest quarter whose accuracy reaches the 0.5 threshold: Q2 (0.6), not Q3 (0.2)
    assert quarter == "2025Q2"
    # Last day of that quarter, the knowledge cutoff of the expert
    cut = indicators.quarter_end(quarter)
    # Check that Q2 2025 ends on 30 June 2025
    assert cut == date(2025, 6, 30)
    # Average over the three references: 2024 counts 1, 2025 its elapsed share, 2026 counts 0
    assert indicators.currency([2024, 2025, 2026], cut) == pytest.approx((1 + 181 / 365) / 3)
    # No quarter reaches the threshold, so there is no cutoff and currency is left to the imputation
    assert indicators.effective_cutoff({"2025Q1": 0.2}, 0.5) is None


def test_quote_and_parsing() -> None:
    # Manuscript text with irregular spacing and a line break, to test whitespace-tolerant matching
    text = "We train   the model for 10 epochs\nwith Adam."
    # A quote that differs only in spacing and line breaks is found: the common block covers all of it
    assert indicators.quote_found("train the model for 10 epochs with Adam", text, 0.9)
    # A quote absent from the text is not found
    assert not indicators.quote_found("we use SGD with momentum 0.9 for training", text, 0.9)
    # The JSON object is extracted from a fenced block, ignoring the surrounding text
    assert parse_json('Sure:\n```json\n{"answer": "B"}\n```') == {"answer": "B"}
    # Text without JSON gives None instead of raising an error
    assert parse_json("no json here") is None
    # The three quarters up to 2026Q2, oldest first
    assert quarters("2026Q2", 3) == ["2025Q4", "2026Q1", "2026Q2"]


def test_latex_edits() -> None:
    # Miniature LaTeX project: main file with a comment and an affiliation, a section, and a bibliography
    files = {
        "main.tex": "\\documentclass{article}\n\\author{A. Smith\\thanks{x}}\n\\affiliation{Univ {X}}\n"
        "\\begin{document}\n\\input{sec}\n% a comment\n\\end{document}",
        "sec.tex": "Accuracy is 57\\% on test.",
        "refs.bbl": "\\bibitem{a} A. Author. Title. 2019.\n\\bibitem{b} B. Author. arXiv:2012.12345, 2021.",
    }
    # Flatten the included files into one text, dropping LaTeX comments
    flat = latex.flatten(files, "main.tex")
    # The included section appears in the flat text, and the LaTeX comment is gone
    assert "Accuracy is 57\\% on test." in flat and "a comment" not in flat
    # Inject one error: replace '57' by '58' in sec.tex; applied counts the replacements made
    edited, applied = latex.inject(files, [{"file_path": "sec.tex", "original_text": "57", "injected_text": "58"}])
    # One replacement was made and the injected value shows in the flattened document
    assert applied == 1 and "58\\%" in latex.flatten(edited, "main.tex")
    # Anonymise the flat text: author names and the old affiliation are replaced by the given one
    shown = latex.with_affiliation(flat, "Some University")
    # The author name and the old affiliation are gone, and the new affiliation line is present
    assert "Smith" not in shown and "Univ {X}" not in shown and "Authors' affiliation: Some University" in shown
    # Publication years found in the bibliography (the arXiv number 2012.12345 is not a year)
    assert latex.reference_years(files, 2026) == [2019, 2021]


class FakeClient:
    """Canned answers in place of Ollama: the first review attempt is not JSON, the judge matches error 1."""

    def __init__(self) -> None:
        # Log of every call as (model, temperature, attempt), checked by the tests
        self.calls: list[tuple[str, float, int]] = []

    def chat(self, model: str, prompt: str, options: dict, fmt: dict | None = None, attempt: int = 0) -> dict:
        # Record this call with its temperature (the tests check temperature 0 for D and T)
        self.calls.append((model, options["temperature"], attempt))
        # The judge model: its reply matches comment 1 to injected error 1
        if model == "judge":
            # Canned judge reply in the JSON format expected by the calibration
            return {"content": '{"matches": [{"error": 1, "comment": 1}]}'}
        # Multiple-choice questions use the answer schema
        if fmt is ANSWER_SCHEMA:
            # Canned multiple-choice answer 'b'
            return {"content": '{"answer": "b"}'}
        # First review attempt: text that is not JSON
        if attempt == 0:
            # An invalid reply, which the measurement retries with the same seed
            return {"content": "not json"}
        # A review comment that flags an error and quotes the manuscript line 'x = 1'
        comment = {"kind": "error", "quote": "x = 1", "description": "wrong"}
        # Valid review on the retry: an overall judgement and one comment
        return {"content": json.dumps({"overall": "high", "comments": [comment]})}


def test_measure_run(tmp_path: Path) -> None:
    # One injected error in main.tex: 'x = 1' becomes 'x = 2', with its metadata
    inj = {"file_path": "main.tex", "original_text": "x = 1", "injected_text": "x = 2", "module": "math",
           "ground_truth_description": "sign"}  # fmt: skip
    # Paper 2401.00001: its clean text, and one injected copy (v1) that carries the error
    paper = Paper("2401.00001", {"main.tex": "x = 1"}, "main.tex", {"copies": [{"copy_id": "v1", "injections": [inj]}]})
    # Tiny sample sizes per block (one paper, two runs, two questions) to keep the test fast
    sizes = {"e_papers": 1, "r_papers": 1, "r_runs": 2, "i_papers": 1, "a_papers": 1, "d_questions": 2}
    # Defaults overridden by the small sizes, the judge model, a temporary data dir and 20 bootstrap resamples
    cfg = load_defaults(CONFIG) | sizes | {"judge": "judge", "data_dir": str(tmp_path), "bootstrap": 20}
    # A four-option question whose correct answer is option b (index 1)
    question = {"question": "q", "options": ["a", "b", "c", "d"], "answer_index": 1}
    # Two dated copies of the question, one per quarter; the second has answer a (index 0)
    dated = [question | {"quarter": "2025Q1"}, question | {"quarter": "2025Q2", "answer_index": 0}]
    # Fake Ollama client with the canned replies above
    client = FakeClient()
    # Run all six blocks (D, T, E, R, I, A) with the domain and dated questions
    r = Measure("model", client, client, cfg, [paper]).run("DTERIA", [question, question], dated)
    # Indicator values computed by the run
    x = r["indicators"]
    # Every review needed one retry with the same seed; none stayed invalid
    assert ("model", cfg["temperature"], 1) in client.calls and r["invalid_answers"] == 0
    # Questions of D and T at temperature 0
    assert ("model", 0.0, 0) in client.calls and cfg["temperature"] != 0.0
    # Relevance: both domain questions are answered correctly, so accuracy 1 gives relevance 1
    assert x["relevance"] == 1.0
    # The judge finds the injected error (TP/N = 1) but the clean copy reports an error (FA = 1): balanced accuracy 1/2
    assert x["reliability"] == 0.5 and r["observations"]["E"]["clean"] == [True]
    # Consistency and independence are both perfect here: no spread across repetitions, no hidden-prompt effect
    assert x["consistency"] == 1.0 and x["independence"] == 1.0
    # No reference years in the manuscript: currency cannot be computed and is left to the imputation
    assert x["currency"] is None
    # The bootstrap interval of relevance collapses to (1, 1) because every resample gives the same value
    assert r["intervals"]["relevance"] == (1.0, 1.0)

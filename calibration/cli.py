"""Command line of the calibration: download the benchmarks, measure the AI experts, write their scores.

Examples::

    python -m calibration download
    python -m calibration run --limit 1                 # pilot: one item per block, shows the indicators
    python -m calibration run --write                   # full measurement, scores written to the examples
    python -m calibration run --offline --write         # recompute from the cache only, no model call
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

from cpweights.defaults import load_defaults
from scipy.stats import norm

from . import data, latex
from .blocks import VARIABLES, Measure, Paper
from .indicators import INTERVAL
from .llm import Client

ROOT: Path = Path(__file__).resolve().parent.parent  # the cpweights project folder
CONFIG: Path = Path(__file__).with_name("config.json")
EXAMPLES: tuple[str, ...] = ("ai_only.json", "hybrid.json")


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line options.

    >>> args = build_parser().parse_args(["run", "--limit", "1", "--blocks", "DT"])
    >>> args.command, args.limit, args.blocks, args.offline
    ('run', 1, 'DT', False)

    :returns: the argument parser
    """
    # Top-level parser; its prog name and description are shown by --help
    parser = argparse.ArgumentParser(
        prog="calibration",
        description="Measure the variables of the AI experts with public benchmarks and Ollama.",
    )
    # Global option: a configuration file to use instead of the default calibration/config.json
    parser.add_argument("--config", type=Path, default=CONFIG, help="configuration file (value + doc per key)")
    # Subcommands; args.command records which one was typed, and one of them is required
    sub = parser.add_subparsers(dest="command", required=True)
    # Subcommand download: fetches the benchmarks, the arXiv sources and the dated questions, no model call
    sub.add_parser("download", help="download benchmarks, arXiv sources and dated questions")
    # Subcommand run: measures the models; its options are declared on this sub-parser below
    run = sub.add_parser("run", help="measure the models and compute their indicators")
    # Models to measure; without this option the list in the configuration is used
    run.add_argument("--models", nargs="+", help="models to measure (default: config)")
    # Blocks to run, one letter each (D, T, E, R, I, A); by default all of them run
    run.add_argument("--blocks", default="DTERIA", help="blocks to run: D T E R I A (default: all)")
    # Pilot option: cap every block at N items, to see the indicators quickly
    run.add_argument("--limit", type=int, help="cap every block at N items (pilot run)")
    # Read the cached model answers only: no model is called and the scores come from the cache
    run.add_argument("--offline", action="store_true", help="use cached responses only, never call the models")
    # Skip the confirmation prompt before the model calls, for unattended runs
    run.add_argument("--yes", action="store_true", help="do not ask for confirmation before calling the models")
    # Also write the measured scores into the example scenario files
    run.add_argument("--write", action="store_true", help="write the scores into examples/ai_only.json and hybrid.json")
    # Hand the complete parser back to the caller, which parses the command line
    return parser


def load_inputs(cfg: dict[str, Any]) -> tuple[list[Paper], list[dict[str, Any]], list[dict[str, Any]]]:
    """Download (once) and load every input of the blocks.

    >>> papers, mmlu, dated = load_inputs(load_defaults(CONFIG))  # doctest: +SKIP
    >>> # -> Paper objects of the audit corpus, MMLU-Pro questions, dated questions (downloads on first use)

    :param cfg: configuration
    :returns: manuscripts, MMLU-Pro questions, dated questions
    """
    # Folder of the downloaded inputs, relative to the project folder
    data_dir = ROOT / cfg["data_dir"]
    # Create the folder if it is missing; exist_ok lets later runs reuse it
    data_dir.mkdir(parents=True, exist_ok=True)
    # Download the audit benchmark once, at the pinned commit, and get the folder it is in
    audit = data.audit(data_dir, cfg["audit_commit"])
    # Manuscripts that have a usable LaTeX source, filled in the loop below
    papers: list[Paper] = []
    # Go through the corpus of the audit benchmark, keeping only as many papers as the largest block needs
    for arxiv_id in data.corpus(audit, cfg["audit_corpus"])[
        : max(cfg[k] for k in ("e_papers", "r_papers", "i_papers", "a_papers"))
    ]:
        # Download the LaTeX source of the paper from arXiv once, or reuse the extracted copy
        folder = data.arxiv_source(data_dir, arxiv_id)
        # arXiv has no LaTeX source for a PDF-only submission, so this paper cannot be used
        if folder is None:
            # Tell the user which paper was skipped
            print(f"  {arxiv_id}: no LaTeX source on arXiv, skipped")
            # Go on with the next paper
            continue
        # Read every text file of the source into a dict from relative path to content
        files = latex.read_source(folder)
        # Build the Paper: its id, its source files, its main .tex file and its injected errors
        papers.append(Paper(arxiv_id, files, latex.toplevel(folder, files), data.manifest(audit, arxiv_id)))
    # Load the MMLU-Pro questions of the configured category (block D)
    mmlu = data.mmlu(data_dir, cfg["mmlu_category"])
    # Load the dated questions of block T, or build them once; the settings come from the configuration
    dated = data.dated(
        data_dir,
        cfg["t_last_quarter"],
        cfg["t_quarters"],
        cfg["t_per_quarter"],
        cfg["t_pool"],
        cfg["t_category"],
        cfg["seed"],
    )
    # Return the three inputs; main passes them to every model
    return papers, mmlu, dated


def measure(
    cfg: dict[str, Any],
    args: argparse.Namespace,
    papers: list[Paper],
    mmlu: list[dict[str, Any]],
    dated: list[dict[str, Any]],
    offline: bool,
) -> dict[str, Any]:
    """Run the blocks for every model.

    >>> measure(cfg, args, papers, mmlu, dated, offline=True)  # doctest: +SKIP
    >>> # -> model -> {"indicators": ..., "observations": ..., "judge_log": [...], "detections": [...]}

    :param cfg: configuration
    :param args: command-line arguments
    :param papers: manuscripts
    :param mmlu: MMLU-Pro questions
    :param dated: dated questions
    :param offline: read the cache only
    :returns: model -> result of :meth:`Measure.run` plus the judge log and the block E detections
    """
    # Run folder: holds the cache of the model answers, the summary and the judge samples
    runs = ROOT / cfg["runs_dir"]
    # Client of the Ollama server with cache folder, timeout and retries; offline=True reads the cache only
    client = Client(
        cfg["ollama_url"], runs / "cache", timeout=cfg["timeout_s"], retries=cfg["retries"], offline=offline
    )
    # Result of each measured model, keyed by model name
    results: dict[str, dict[str, Any]] = {}
    # Measure the models given on the command line, or else the ones in the configuration
    for model in args.models or cfg["models"]:
        # Say which model is handled, and whether its answers come from the cache or are measured now
        print(f"{'checking cache' if offline else 'measuring'}: {model}")
        # Measure object for this model; one client serves as both the model client and the judge client
        m = Measure(model, client, client, cfg | {"data_dir": str(ROOT / cfg["data_dir"])}, papers, args.limit)
        # Run the chosen blocks, then add the judge log and the block E detections to the result
        results[model] = m.run(args.blocks.upper(), mmlu, dated) | {"judge_log": m.log, "detections": m.detections}
    # Results of all models, keyed by model name
    return results


def main(argv: list[str] | None = None) -> None:
    """Entry point.

    >>> main(["run", "--offline", "--limit", "1"])  # doctest: +SKIP
    >>> # prints the inputs and the indicators recomputed from the cache

    :param argv: command-line arguments (defaults to ``sys.argv``)
    """
    # Parse the command line; argv=None means the arguments in sys.argv
    args = build_parser().parse_args(argv)
    # Load the configuration: the value of each key, read from the chosen file
    cfg = load_defaults(args.config)
    # Download whatever is missing and load the three inputs
    papers, mmlu, dated = load_inputs(cfg)
    # Report how many inputs were loaded, as a check before the slow measurement starts
    print(f"inputs: {len(papers)} manuscripts, {len(mmlu)} MMLU-Pro questions, {len(dated)} dated questions")
    # The download command ends here: the inputs are now on disk
    if args.command == "download":
        # Stop before any model is measured
        return
    # Models to measure: the command-line list, or else the one in the configuration
    models = args.models or cfg["models"]
    # The judge must not be a measured model, so that no model grades its own answers
    if cfg["judge"] in models:
        # Stop with an error when the judge is one of the measured models
        sys.exit(f"the judge {cfg['judge']} must differ from the measured models")
    # Offline pass first: how many calls are still needed (judge calls of unreviewed copies are not counted yet)
    missing = sum(r["missing_calls"] for r in measure(cfg, args, papers, mmlu, dated, offline=True).values())
    # Ask before calling models, only when answers are missing from the cache and the run is online
    if missing and not args.offline:
        # Say how many model calls are still needed
        print(f"at least {missing} model calls are needed (more for the judge once the reviews exist)")
        # Unless --yes was given, wait for the answer y; any other answer stops the run
        if not args.yes and input("proceed? [y/N] ").strip().lower() != "y":
            # Exit with an error status when the user declined
            sys.exit(1)
    # Run the blocks for every model: from the cache with --offline, otherwise calling the models
    results = measure(cfg, args, papers, mmlu, dated, offline=args.offline)
    # Print the indicators and write the summary, the detections and the judge samples
    summary = report(cfg, args, results)
    # Update the example scenario files only when --write was given
    if args.write:
        # Put the measured scores into examples/ai_only.json and examples/hybrid.json
        write_examples(cfg, summary)


def report(cfg: dict[str, Any], args: argparse.Namespace, results: dict[str, Any]) -> dict[str, Any]:
    """Print the indicators, save the summary and a sample of the judge decisions.

    >>> summary = report(cfg, args, measure(cfg, args, papers, mmlu, dated, offline=True))  # doctest: +SKIP
    >>> # writes runs/summary.json, runs/detections.csv and runs/judge_sample_<model>.csv; 6 scores per model

    :param cfg: configuration
    :param args: command-line arguments
    :param results: per-model results
    :returns: the summary
    """
    # Run folder where the summary, the detections and the judge samples are written
    runs = ROOT / cfg["runs_dir"]
    # Create the run folder if it is missing
    runs.mkdir(parents=True, exist_ok=True)
    # Digests of the models from the Ollama server; empty when the server is not running (offline recomputation)
    digests: dict[str, str] = {}
    # Ask the server for the digests; a failure must not stop the report
    try:
        # Query the server with a short timeout and a single retry
        digests = Client(cfg["ollama_url"], runs / "cache", timeout=30, retries=1).digests()
    # Any error (server down, timeout) is ignored, and the report goes on without digests
    except Exception:
        # Keep the empty digests and carry on
        pass
    # Summary of the run: date, pilot limit, blocks and configuration; the models are added below
    summary = {
        "date": date.today().isoformat(),
        "limit": args.limit,
        "blocks": args.blocks,
        "config": cfg,
        "models": {},
    }
    # Build the report of each model
    for model, r in results.items():
        # Indicator values of this model, by variable; None when a variable could not be measured
        x = r["indicators"]
        # Variables without a value, which get the imputation value in the scores
        imputed = [v for v in VARIABLES if x[v] is None]
        # Scores rounded to 3 decimals; a missing indicator takes the configured imputation value
        scores = {v: round(cfg["impute"] if x[v] is None else x[v], 3) for v in VARIABLES}
        # Store this model's scores, imputed variables, intervals, call counts, digest and observations
        summary["models"][model] = {
            "scores": scores,
            "imputed": imputed,
            "intervals": r["intervals"],
            "missing_calls": r["missing_calls"],
            "invalid_answers": r["invalid_answers"],
            "digest": digests.get(model, ""),
            "observations": r["observations"],
        }
        # Print a header for the model: missing calls, invalid answers and imputed variables
        print(
            f"\n{model}  (missing calls: {r['missing_calls']}, invalid answers: {r['invalid_answers']}, "
            f"imputed: {imputed or 'none'})"
        )
        # Print one line per variable: its score and, when there is one, its confidence interval
        for v in VARIABLES:
            # Bootstrap interval of this variable; None when there is none
            ci = r["intervals"][v]
            # Mark imputed variables; otherwise show the interval, or nothing when there is none
            note = "  (imputed)" if v in imputed else f"  [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
            # Print the variable name, its score and the note
            print(f"  {v:14} {scores[v]:.3f}{note}")
        # Judge decisions of this model, the population the sample is drawn from
        log = r["judge_log"]
        # Seeded random subset of the judge decisions, at least one when any exist
        sample = random.Random(cfg["seed"]).sample(log, max(1, round(cfg["judge_sample"] * len(log)))) if log else []
        # Open the CSV of this model's judge sample; the model name is cleaned to a safe file name
        with open(runs / f"judge_sample_{re.sub(r'[^A-Za-z0-9.-]', '_', model)}.csv", "w", newline="") as f:
            # CSV writer: one row per sampled decision
            writer = csv.DictWriter(f, fieldnames=["model", "paper", "copy", "task", "item", "decision"])
            # Write the column names as the first row
            writer.writeheader()
            # Write the sampled decisions
            writer.writerows(sample)
    # Save the summary as JSON; default=str writes any value that JSON cannot hold as its text
    (runs / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    # Outcome of block E per injected error and per clean copy, input of `python -m calibration.crossval`
    with open(runs / "detections.csv", "w", newline="") as f:
        # CSV writer: one row per injected error and per clean copy, with its flag
        writer = csv.DictWriter(f, fieldnames=["model", "paper", "copy", "error", "flag"])
        # Column names as the first row
        writer.writeheader()
        # Write the detections of every model; a model without detections adds no rows
        writer.writerows(row for r in results.values() for row in r.get("detections", []))
    # Tell the user where the summary was saved
    print(f"\nsummary: {runs / 'summary.json'}")
    # Give the summary back to main, which passes it to write_examples
    return summary


def sigma_of(interval: list[float] | None) -> float | None:
    """Standard deviation of the error of a score from its bootstrap interval.

    The interval runs from the 5th to the 95th percentile, which lie :math:`\\Phi^{-1}(0.95)` standard deviations
    below and above the mean of a normal distribution, so :math:`\\sigma = (u - l) / (2\\,\\Phi^{-1}(0.95))`.

    >>> round(sigma_of([0.4, 0.729]), 3)
    0.1
    >>> sigma_of(None) is None
    True

    :param interval: bootstrap interval ``[l, u]`` of the score, None when there is none
    :returns: the standard deviation, None without an interval
    """
    # No interval, no standard deviation: the model then uses its default
    if interval is None:
        # Signal that the standard deviation is unknown
        return None
    # Width $u-l$ divided by $2\,\Phi^{-1}(0.95)$, the width of the interval in standard deviations
    return (interval[1] - interval[0]) / (2 * float(norm.ppf(INTERVAL[1] / 100)))


def write_examples(cfg: dict[str, Any], summary: dict[str, Any]) -> None:
    """Write the measured scores of the AI experts, and the standard deviations of :func:`sigma_of`, into the example
    scenarios.

    >>> write_examples(cfg, summary)  # doctest: +SKIP
    >>> # rewrites examples/ai_only.json and examples/hybrid.json with the scores and their standard deviations

    :param cfg: configuration
    :param summary: summary of :func:`report`
    """
    # Update each example scenario file (ai_only.json and hybrid.json)
    for name in EXAMPLES:
        # Full path of the scenario file in the examples folder
        path = ROOT / "examples" / name
        # Read the scenario, with its model settings and its experts
        scenario = json.loads(path.read_text())
        # Visit every expert of the scenario
        for expert in scenario["experts"]:
            # Summary entry of this expert, found by name; None when the model was not measured in this run
            m = summary["models"].get(expert["name"])
            # Keep the current values of an expert that was not measured
            if m is None:
                # Go on with the next expert
                continue
            # Replace the placeholder scores with the measured ones
            expert["scores"] = m["scores"]
            # Standard deviation of each measured score from its bootstrap interval; imputed variables keep the default
            sigma: dict[str, float] = {}
            # Visit every variable with its interval
            for v, interval in m["intervals"].items():
                # Standard deviation from the interval, None when there is no interval
                s: float | None = sigma_of(interval)
                # Keep it only for a measured variable with an interval
                if s is not None and v not in m["imputed"]:
                    # Rounded like the scores
                    sigma[v] = round(s, 3)
            # Replace the placeholder standard deviations with the measured ones
            expert["sigma"] = sigma
        # Current description of the scenario, which decides the wording of the sentence replaced below
        description = scenario["model"].get("description", "")
        # Replace the sentence on synthetic scores: human scores stay synthetic, AI scores are now measured
        scenario["model"]["description"] = re.sub(
            r"All scores are synthetic.*",
            (
                "Human scores are synthetic; AI scores are measured with " "`python -m calibration`."
                if "human" in description.lower()
                else "AI scores are measured with `python -m calibration`."
            ),
            description,
        )
        # Write the scenario back in the layout of the example files (see dump)
        path.write_text(dump(scenario))
        # Tell the user which file was written
        print(f"written: {path}")


def dump(obj: Any) -> str:
    """JSON with two-space indentation, numeric lists and score objects on one line (as the example files).

    >>> print(dump({"universe": [0.0, 1.0, 501], "scores": {"relevance": 0.5, "currency": 0.9}}), end="")
    {
      "universe": [0.0, 1.0, 501],
      "scores": {"relevance": 0.5, "currency": 0.9}
    }

    :param obj: content
    :returns: text
    """
    # Serialise with two-space indentation; ensure_ascii=False keeps accented letters as they are
    text = json.dumps(obj, indent=2, ensure_ascii=False)
    # Put each numeric list on one line, such as [0.0, 1.0, 501], as in the example files
    text = re.sub(r"\[\s+([-0-9.,\s]+?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]", text)
    # Put each score object on one line, joining the lines of its entries with single spaces
    text = re.sub(
        r'"scores": \{\s+(.*?)\s+\}',
        lambda m: '"scores": {' + " ".join(line.strip() for line in m.group(1).splitlines()) + "}",
        text,
        flags=re.S,
    )
    # End the file with a newline, as the example files do
    return text + "\n"

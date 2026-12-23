"""Command-line interface.

Examples::

    python -m cpweights examples/hybrid.json
    python -m cpweights examples/ai_only.json examples/human_only.json examples/hybrid.json --sensitivity --out results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import report, robustness, sensitivity
from .defaults import DEFAULTS
from .mamdani import mamdani
from .method import COHERENT, METHODS, Engine, Result, evaluate
from .model import ExpertKind, load_model


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line options.

    >>> args = build_parser().parse_args(["examples/human_only.json", "--methods", "max-normalized"]); args.methods
    ['max-normalized']

    :returns: the argument parser
    """
    # create the argument parser; its description is shown by --help
    parser = argparse.ArgumentParser(
        prog="cpweights",
        description="Weight human and artificial experts with conditional-probability operations on a fuzzy "
        "rule base, compared with a classic Mamdani system.",
    )
    # positional argument: one or more scenario JSON files, read as paths
    parser.add_argument("config", nargs="+", type=Path, help="scenario JSON file(s)")
    # --methods: one or more aggregation methods, each checked against METHODS (default in defaults.json)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=DEFAULTS["methods"],
        help="rule aggregation methods",
    )
    # --partition / --no-partition: overrides the partition setting of the file; None keeps the file's value
    parser.add_argument(
        "--partition",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="treat the terms of each variable as exclusive claims (overrides the file)",
    )
    # --sensitivity: flag that turns on the sensitivity analysis
    parser.add_argument("--sensitivity", action="store_true", help="run the sensitivity analysis")
    # --prior-samples: number of Dirichlet draws of the priors
    parser.add_argument(
        "--prior-samples",
        type=int,
        default=DEFAULTS["prior_samples"],
        help="Dirichlet draws of the priors",
    )
    # --concentration: Dirichlet concentration of the prior draws
    parser.add_argument(
        "--concentration",
        type=float,
        default=DEFAULTS["concentration"],
        help="Dirichlet concentration",
    )
    # --mc-samples: number of perturbed membership matrices (Monte Carlo draws)
    parser.add_argument(
        "--mc-samples",
        type=int,
        default=DEFAULTS["mc_samples"],
        help="perturbed membership matrices",
    )
    # --epsilon: half-width of the uniform noise added to the memberships
    parser.add_argument(
        "--epsilon",
        type=float,
        default=DEFAULTS["epsilon"],
        help="half-width of the membership noise",
    )
    # --seed: random seed, so that the random draws can be reproduced
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"], help="random seed")
    # --out: folder where every table is saved as CSV; nothing is saved when it is omitted
    parser.add_argument("--out", type=Path, help="folder where every table is saved as CSV")
    # --compare-partition: flag that also compares the robust orders without and with the partition
    parser.add_argument(
        "--compare-partition",
        action="store_true",
        help="compare coherent robustness without and with the partition assumption",
    )
    # --plots: flag that saves the figures, in --out or in ./figures
    parser.add_argument(
        "--plots",
        action="store_true",
        help="save the figures (in --out, or in ./figures)",
    )
    # --fig-format: file format of the saved figures, one of png, pdf or svg
    parser.add_argument(
        "--fig-format",
        choices=("png", "pdf", "svg"),
        default=DEFAULTS["fig_format"],
        help="figure file format",
    )
    # hand the configured parser back to the caller
    return parser


def run(path: Path, args: argparse.Namespace) -> tuple[str, dict[str, pd.DataFrame]]:
    """Compute every table for one scenario, and its figures when asked.

    >>> name, tables = run(Path("examples/human_only.json"), build_parser().parse_args(["examples/human_only.json"]))
    >>> name, list(tables)[:2]
    ('human_only', ['memberships', 'supports_max-normalized'])

    :param path: scenario file
    :param args: parsed options
    :returns: scenario name and tables keyed by name
    """
    # load the scenario; --partition, when given, overrides the partition flag of the file
    model = load_model(path, partition=args.partition)
    # build the rule engine once and share it between methods
    engine = Engine(model)
    # evaluate each requested conditional-probability method; the Mamdani benchmark comes next
    results = {m: evaluate(model, m, engine=engine) for m in args.methods}
    # crisp Mamdani benchmark: one output value per expert
    y = mamdani(model)
    # first table: the membership matrix of the experts, without the type events
    tables = {"memberships": report.memberships(model)}
    # one support table per method, with the label supports and the expected output G_i
    tables |= {f"supports_{m}": report.supports(model, r) for m, r in results.items()}
    # final weights of every method next to the Mamdani weights, with their ranks
    tables["weights"] = report.weights(model, results, y)
    # the first coherent method computed, or None when no coherent method was requested
    coherent: Result | None = next((results[m] for m in COHERENT if m in results), None)
    # the robust order needs a coherent result and depends on the interval only, not on the attitude
    if coherent is not None:
        # robust order table computed from the coherent result
        tables["robust_order"] = report.robust(model, coherent)
        # experts outside the coherent interval and robust pairs contradicted, for every method and Mamdani
        tables["coherence"] = report.coherence(model, results, y)
    # run the sensitivity analysis only when --sensitivity is given
    if args.sensitivity:
        # draw the Dirichlet priors: a summary per method, and the percentile ranges of each expert's weight
        tables["sens_priors"], tables["sens_prior_ranges"] = sensitivity.priors(
            model,
            results,
            samples=args.prior_samples,
            concentration=args.concentration,
            seed=args.seed,
        )
        # ranking stability under random noise on the memberships (--mc-samples draws, --epsilon half-width)
        tables["sens_memberships"] = sensitivity.memberships(
            model,
            engine,
            args.methods,
            samples=args.mc_samples,
            epsilon=args.epsilon,
            seed=args.seed,
        )
        # proposed weights and robust pairs for other standard deviations of the output terms
        tables["sens_output_sigma"] = sensitivity.output_sigma(model)
        # fuzzy methods with the degrees of a threshold condition added instead of maximised
        tables["threshold_sum"] = robustness.threshold_sum(model)
        # ranking robustness for other standard deviations of the human scores, only when there are human experts
        if any(x["kind"] == ExpertKind.H for x in model.experts):
            # one row per standard deviation of human_sigmas
            tables["sens_human_sigma"] = robustness.human_sigma(model)
    # compare the coherent robust orders without and with the partition assumption, only when asked
    if args.compare_partition:
        # intervals and summary of the coherent ranking, computed without and with the partition
        tables["partition_intervals"], tables["partition_summary"] = robustness.compare_partition(path)
    # save the figures only when --plots is given
    if args.plots:
        # import the plotting module only here, because matplotlib is an optional dependency
        from . import plots

        # draw and save every figure in a folder named after the scenario, inside --out or ./figures
        plots.save_all(
            model,
            results,
            y,
            tables,
            (args.out or Path("figures")) / model.name,
            args.fig_format,
        )
    # return the scenario name and all tables, for the caller to print or save
    return model.name, tables


def main(argv: list[str] | None = None) -> None:
    """Run the CLI: print every table and optionally save it as CSV.

    >>> main(["examples/human_only.json", "--methods", "coherent-pessimistic", "--out", "results"])  # doctest: +SKIP
    <BLANKLINE>
    === ai_only ===
    ...

    :param argv: command-line arguments (defaults to ``sys.argv``)
    """
    # parse the command line; argv None means sys.argv
    args = build_parser().parse_args(argv)
    # widen the pandas console output so that wide tables are not wrapped
    pd.set_option("display.width", DEFAULTS["display_width"])
    # format string such as "{:.3f}", built from the digits default, to print the floats
    number = f"{{:.{DEFAULTS['digits']}f}}"
    # process each scenario file in the order given on the command line
    for path in args.config:
        # compute every table of this scenario
        name, tables = run(path, args)
        # print a header with the scenario name
        print(f"\n=== {name} ===")
        # print the tables one by one, in the order they were computed
        for key, df in tables.items():
            # print the table title, then the table with floats rounded by the number format
            print(f"\n--- {key} ---\n{df.to_string(float_format=number.format)}")
            # save the CSV files only when an output folder was given
            if args.out:
                # one sub-folder per scenario inside the output folder
                folder = args.out / name
                # create that folder and any missing parent, if it does not exist yet
                folder.mkdir(parents=True, exist_ok=True)
                # write the table to a CSV file named after its key
                df.to_csv(folder / f"{key}.csv")


if __name__ == "__main__":
    main()

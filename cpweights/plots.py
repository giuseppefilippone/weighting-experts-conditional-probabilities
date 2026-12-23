"""Static figures of weights, robust order and sensitivity (matplotlib)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .defaults import DEFAULTS  # noqa: E402
from .mamdani import mamdani_weights  # noqa: E402
from .method import Result  # noqa: E402
from .paper import camel  # noqa: E402
from .model import Model, membership  # noqa: E402

# Colour and label of the partition settings.
SETTINGS: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in DEFAULTS["partition_styles"].items()}
# Colour and marker of each method: the marker is a colour-free cue.
STYLE: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in DEFAULTS["method_styles"].items()}
# Legend to the right of the axes, one entry per row.
RIGHT: dict = {"loc": "center left", "bbox_to_anchor": (1.02, 0.5), "ncols": 1}
# Legend label of each method.
LABELS: dict[str, str] = {
    "max-normalized": "Max normalized",
    "noisy-OR": "Noisy-OR",
    "product": "Product",
    "coherent-pessimistic": "Coherent, pessimistic",
    "coherent-optimistic": "Coherent, optimistic",
    "mamdani": "Mamdani",
}
INK, MUTED, GRID, AXIS = (DEFAULTS["colors"][k] for k in ("ink", "muted", "grid", "axis"))

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": DEFAULTS["font_size"],
        "axes.titlesize": DEFAULTS["font_size"] + 1,
        "axes.titleweight": "bold",
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.dpi": DEFAULTS["dpi"],
        "savefig.bbox": "tight",
    }
)


def save_all(
    model: Model,
    results: dict[str, Result],
    y: np.ndarray,
    tables: dict[str, pd.DataFrame],
    folder: Path,
    fmt: str = DEFAULTS["fig_format"],
) -> list[Path]:
    """Draw every figure available for one scenario.

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> from cpweights.method import evaluate; from cpweights.mamdani import mamdani
    >>> pes = "coherent-pessimistic"
    >>> paths = save_all(m, {pes: evaluate(m, pes)}, mamdani(m), {}, folder)  # doctest: +SKIP
    >>> [p.name for p in paths]  # doctest: +SKIP
    ['weights.png', 'output_labels.png']

    :param model: the model
    :param results: results keyed by method
    :param y: crisp Mamdani outputs
    :param tables: tables of :func:`cpweights.cli.run`; sensitivity figures need their tables
    :param folder: output folder
    :param fmt: file format accepted by matplotlib (png, pdf, svg)
    :returns: paths of the saved figures
    """
    # create the output folder and any missing parent folders
    folder.mkdir(parents=True, exist_ok=True)
    # dictionary of figures to save, keyed by file name; the weights figure comes first
    figures = {"weights": weights(model, results, y), "output_labels": output_labels(model)}
    # the sensitivity figures exist only when the sensitivity analysis was run
    if "sens_prior_ranges" in tables:
        # figure of the prior sensitivity, drawn from the percentile table
        figures["sens_priors"] = sens_priors(model, tables["sens_prior_ranges"])
        # figure of the ranking stability under membership noise
        figures["sens_memberships"] = sens_memberships(model, tables["sens_memberships"])
    # the partition figures exist only when the partition comparison was run
    if "partition_summary" in tables:
        # figure of the coherent intervals without and with the partition
        figures["partition_intervals"] = partition_intervals(
            model, tables["partition_intervals"], tables["partition_summary"]
        )
        # figure of the fixed part of the ranking without and with the partition
        figures["partition_summary"] = partition_summary(model, tables["partition_summary"])
    # collect the paths of the saved files
    paths: list[Path] = []
    # save every figure as name.format in the output folder
    for name, fig in figures.items():
        # full path of this figure, for example weights.png
        path = folder / f"{name}.{fmt}"
        # write the figure to disk
        fig.savefig(path)
        # close the figure to free its memory, so that many figures do not pile up
        plt.close(fig)
        # remember where the figure was written
        paths.append(path)
    # return the paths of all saved figures
    return paths


def weights(model: Model, results: dict[str, Result], y: np.ndarray) -> plt.Figure:
    """Final weights of every method and of Mamdani as grouped vertical bars, one group per expert.

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> from cpweights.method import evaluate; from cpweights.mamdani import mamdani
    >>> pes = "coherent-pessimistic"
    >>> fig = weights(m, {pes: evaluate(m, pes)}, mamdani(m)); fig.axes[0].get_title()
    'Expert weights by method (human only)'
    >>> plt.close(fig)

    :param model: the model
    :param results: results keyed by method
    :param y: crisp Mamdani outputs
    :returns: the figure
    """
    # one bar series per method, with the Mamdani weights appended as the last series
    series: dict[str, np.ndarray] = {m: r["weights"] for m, r in results.items()} | {"mamdani": mamdani_weights(y)}
    # expert names, used as the x-axis labels
    names: list[str] = _names(model)
    # x position of each expert group: 0, 1, 2 and so on
    cols: np.ndarray = np.arange(len(names))
    # width of one bar, so that all the series fit in a group of 0.8 units
    width: float = 0.8 / len(series)
    # create the figure, wider when there are more experts
    fig, ax = plt.subplots(figsize=(1.6 + 1.4 * len(names), 3.6))
    # draw the bars one series at a time; k is the position of the series inside each group
    for k, (method, w) in enumerate(series.items()):
        # Bars slightly narrower than their slot leave a gap; the value is written above each bar
        bars = ax.bar(
            cols + (k - (len(series) - 1) / 2) * width,
            w,
            width=0.85 * width,
            color=STYLE[method][0],
            label=LABELS[method],
        )
        # write each bar's value above it, rotated to save horizontal space
        ax.bar_label(bars, fmt="%.3f", rotation=90, padding=2, fontsize=6, color=INK)
    # leave room above the tallest bar for its value label
    ax.margins(y=0.15)
    # name each expert group on the x-axis; long names are rotated and right-aligned
    ax.set_xticks(
        cols,
        names,
        rotation=20 if max(map(len, names)) > 4 else 0,
        ha="right" if max(map(len, names)) > 4 else "center",
    )
    # hide the vertical grid lines, keeping only the horizontal ones
    ax.grid(axis="x", visible=False)
    # y-axis label with the weight pi_i
    ax.set_ylabel("Weight $\\pi_i$")
    # title with the scenario name, for example 'human only'
    ax.set_title(f"Expert weights by method ({_scenario(model)})")
    # legend to the right of the axes, one entry per method
    ax.legend(**RIGHT)
    # return the figure
    return fig


def output_labels(model: Model) -> plt.Figure:
    """Membership functions of the output terms, with the centroid :math:`g_\\lambda` of each term marked on its curve.

    >>> from cpweights.model import load_model; fig = output_labels(load_model("examples/human_only.json"))
    >>> [t.get_text() for t in fig.axes[0].texts][:2]
    ['VeryLow', '0.099']
    >>> plt.close(fig)

    :param model: the model
    :returns: the figure
    """
    # centroid g_lambda of every output term
    g: dict[str, float] = model.centroids
    # create a wide, short figure for the unit interval of the output variable
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    # draw each term in its colour, from the lowest to the highest, with its name above the peak and its centroid
    for (lab, pts), color in zip(model.labels.items(), DEFAULTS["output_term_colors"], strict=True):
        # membership function $\mu_\lambda(y)$ on the Mamdani grid
        mu: np.ndarray = membership(model.universe, pts, model.label_sigma)
        # support [a, c] of a piecewise-linear term, so that its zero parts do not overlap on the axis; a two-point
        # term with an error is positive everywhere and is drawn on the whole universe
        on: np.ndarray = (model.universe >= pts[0]) & (model.universe <= pts[-1]) if len(pts) > 2 else mu >= 0
        # curve of the term on its support
        ax.plot(model.universe[on], mu[on], color=color, lw=2)
        # height $\mu_\lambda(g_\lambda)$ of the curve at the centroid
        top: float = float(membership(np.array([g[lab]]), pts, model.label_sigma)[0])
        # name of the term above its peak b, or above the middle of its interval for a two-point term
        ax.text(pts[1] if len(pts) > 2 else sum(pts) / 2, 1.08, lab, ha="center", va="bottom", fontsize=8)
        # dotted line from the axis to the curve at the centroid
        ax.vlines(g[lab], 0, top, color=color, lw=1, ls=":")
        # dot on the curve at the centroid
        ax.plot(g[lab], top, "o", color=color, ms=5)
        # side of the dot for the value: left when the centroid lies left of the peak, as for VeryHigh, else right;
        # isclose keeps a triangle, whose centroid is its peak up to rounding, on the right
        side: int = -1 if g[lab] < pts[1] and not np.isclose(g[lab], pts[1]) else 1
        # value of the centroid next to its dot, on the side away from the other curve of the term
        ax.annotate(f"{g[lab]:.3f}", (g[lab], top), xytext=(5 * side, 0), textcoords="offset points",
                    ha="left" if side > 0 else "right", va="center", fontsize=7)  # fmt: skip
    # unit interval on x and room above 1 for the term names
    ax.set(xlim=(0, 1), ylim=(0, 1.22), xlabel="Output $y$", ylabel="Membership degree")
    # no tick above 1, where the names are
    ax.set_yticks([0, 0.5, 1])
    # hide the vertical grid lines, keeping only the horizontal ones
    ax.grid(axis="x", visible=False)
    # return the figure
    return fig


def sens_priors(model: Model, spread: pd.DataFrame) -> plt.Figure:
    """Weights under Dirichlet draws of the priors: dot at the median, whisker between the low and high
    percentiles of ``prior_percentiles`` in ``defaults.json``.

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> from cpweights.method import evaluate; from cpweights.sensitivity import priors
    >>> fig = sens_priors(m, priors(m, {"coherent-pessimistic": evaluate(m, "coherent-pessimistic")}, samples=20)[1])
    >>> len(fig.axes); plt.close(fig)
    1

    :param model: the model
    :param spread: percentile table of :func:`cpweights.sensitivity.priors`
    :returns: the figure
    """
    # percentile levels of the whisker ends and of the median, from defaults.json
    lo, mid, hi = DEFAULTS["prior_percentiles"]
    # per method, the (median, low, high) columns of the percentile table, one value per expert
    series = {
        m: tuple(spread.loc[m].loc[_names(model)].iloc[:, i].to_numpy() for i in (1, 0, 2))
        for m in spread.index.unique("method")
    }
    # create the figure with one row per expert and one sub-row per method
    fig, ax = _figure(len(model.experts), len(series))
    # draw a dot at the median and a whisker over the percentile range, for every method
    _dot_whisker(ax, _names(model), series)
    # x-axis label: the weight, and what the dot and the line show
    ax.set_xlabel(f"Weight $\\pi_i$ (dot: median; line: {lo:g}th-{hi:g}th percentile)")
    # title with the scenario name
    ax.set_title(f"Weights under random prior probabilities ({_scenario(model)})")
    # return the figure
    return fig


def sens_memberships(model: Model, table: pd.DataFrame) -> plt.Figure:
    """Ranking stability under membership noise: whole ranking (Kendall tau) and first place (% of draws).

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> from cpweights.method import Engine; from cpweights.sensitivity import memberships
    >>> fig = sens_memberships(m, memberships(m, Engine(m), ["max-normalized"], samples=5))
    >>> len(fig.axes); plt.close(fig)
    2

    :param model: the model
    :param table: table of :func:`cpweights.sensitivity.memberships`
    :returns: the figure
    """
    # two side-by-side panels, for the whole ranking and for the first place, sharing the method axis
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.2 + 0.35 * len(table)), sharey=True)
    # bar colour of each method, in table order
    colors = [STYLE[m][0] for m in table.index]
    # the two panels: column, upper x-limit, title, axis label and number format
    panels = (
        (
            "kendall_tau",
            1,
            "Whole ranking",
            "Mean Kendall $\\tau$ (1 = same order)",
            "{:.2f}",
        ),
        (
            "top_unchanged_pct",
            100,
            "First place",
            "Draws with the same first expert (%)",
            "{:.0f}%",
        ),
    )
    # draw one panel per measure
    for ax, (col, top, title, label, text) in zip(axes, panels, strict=True):
        # horizontal bars of this measure, one per method, labelled with the method name
        ax.barh([LABELS[m] for m in table.index], table[col], color=colors, height=0.6)
        # x-axis from the lower of 0 and the smallest value up to the limit, with its label
        ax.set(xlim=(min(0.0, table[col].min()), top), xlabel=label)
        # panel title
        ax.set_title(title, fontsize=9)
        # write each value next to its bar, since there are few and they must be read exactly
        for k, v in enumerate(table[col]):
            # place the value just to the right of the bar, vertically centred on it
            ax.text(v + 0.01 * top, k, text.format(v), va="center", color=INK, fontsize=8)
    # first method at the top
    axes[0].invert_yaxis()
    # overall title with the scenario name
    fig.suptitle(
        f"Ranking stability under membership noise ({_scenario(model)})",
        y=1.04,
        fontweight="bold",
    )
    # return the figure
    return fig


def partition_intervals(model: Model, intervals: pd.DataFrame, summary: pd.DataFrame) -> plt.Figure:
    """Intervals :math:`p_i [\\ell_i, u_i]` without and with the partition; no overlap means a robust order.

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> from cpweights.robustness import compare_partition
    >>> intervals, summary = compare_partition("examples/human_only.json")
    >>> fig = partition_intervals(m, intervals, summary); fig.axes[0].get_title(); plt.close(fig)
    'Coherent intervals of $p_i\\\\,[\\\\ell_i, u_i]$ (human only)'

    :param model: the model
    :param intervals: interval table of :func:`cpweights.robustness.compare_partition`
    :param summary: summary table of :func:`cpweights.robustness.compare_partition`
    :returns: the figure
    """
    # expert names for the x-axis
    names = _names(model)
    # x position of each expert
    cols = np.arange(len(names))
    # figure with one slot per expert, wider when there are more experts
    fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(names), 3.4))
    # settings that were computed, free before partition (a free setting with too many atoms is missing)
    shown: list[str] = [s for s in SETTINGS if s in summary.index]
    # draw them side by side, free to the left and partition to the right, or centred when there is one
    for off, setting in zip(np.linspace(-0.2, 0.2, len(shown)) if len(shown) > 1 else [0.0], shown, strict=True):
        # colour and legend label of this setting
        color, label = SETTINGS[setting]
        # lower and upper ends p_i l_i and p_i u_i of the intervals of this setting, one value per expert
        lo, hi = (intervals.loc[setting].loc[names, c].to_numpy() for c in ("pq_lo", "pq_hi"))
        # Error-bar style interval from the lower to the upper bound, no central value; half-widths clipped at 0
        # because a degenerate interval can come out as -1e-17 from rounding
        ax.errorbar(
            cols + off,
            (lo + hi) / 2,
            yerr=np.clip(hi - lo, 0.0, None) / 2,
            fmt="none",
            ecolor=color,
            elinewidth=2.5,
            capsize=7,
            capthick=2.5,
            label=label,
        )
    # label the x-axis with the expert names, rotated to fit
    ax.set_xticks(cols, names, rotation=20, ha="right")
    # no vertical grid lines
    ax.grid(axis="x", visible=False)
    # y-axis label: the product p_i [l_i, u_i], and what the intervals mean
    ax.set_ylabel("$p_i\\,[\\ell_i, u_i]$ (disjoint intervals: robust order)")
    # title with the scenario name
    ax.set_title(f"Coherent intervals of $p_i\\,[\\ell_i, u_i]$ ({_scenario(model)})")
    # legend to the right, one entry per setting
    ax.legend(**RIGHT)
    # return the figure
    return fig


def partition_summary(model: Model, summary: pd.DataFrame) -> plt.Figure:
    """How much of the ranking is fixed without and with the partition: three measures side by side.

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> from cpweights.robustness import compare_partition
    >>> fig = partition_summary(m, compare_partition("examples/human_only.json")[1]); len(fig.axes); plt.close(fig)
    5

    :param model: the model
    :param summary: summary table of :func:`cpweights.robustness.compare_partition`
    :returns: the figure
    """
    # panels as (title, values, cell texts, x-limits): the share of robust pairs comes first
    panels = [
        (
            "Robust pairs (%)",
            100 * summary["robust_pairs"] / summary["pairs"],
            [f"{a}/{b}" for a, b in zip(summary["robust_pairs"], summary["pairs"], strict=True)],
            (0, 100),
        )
    ]
    # the ranking panels exist only when the summary has the admissible-ranking column
    if "admissible_rankings" in summary:
        # add the share of admissible rankings as a percentage panel
        panels += [
            (
                "Admissible rankings (%)",
                100 * summary["admissible_rankings"] / summary["rankings"],
                [f"{a}/{b}" for a, b in zip(summary["admissible_rankings"], summary["rankings"], strict=True)],
                (0, 100),
            ),
        ]
        # add one minimum Kendall tau panel per method, with the x-axis from -1 to 1
        panels += [
            (
                f"Min. Kendall $\\tau$, {col.rsplit('_', 1)[1]}",
                summary[col],
                [f"{v:+.2f}" for v in summary[col]],
                (-1, 1),
            )
            for col in summary.columns
            if col.startswith("min_kendall_tau_")
        ]
    # one panel per entry, side by side, sharing the y-axis
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(2.6 * len(panels) + 0.4, 2.0),
        sharey=True,
        squeeze=False,
    )
    # colour of each setting, used in every panel
    colors = [SETTINGS[s][0] for s in summary.index]
    # draw one panel per entry
    for ax, (title, values, texts, xlim) in zip(axes[0], panels, strict=True):
        # one horizontal bar per setting, coloured by the setting
        ax.barh(
            [SETTINGS[s][1] for s in summary.index],
            values,
            color=colors,
            height=0.55,
        )
        # x-limits and title of this panel
        ax.set(xlim=xlim, title=title)
        # smaller font for the panel title
        ax.title.set_fontsize(9)
        # vertical line at zero, the reference for the bars
        ax.axvline(0, color=AXIS, lw=1)
        # write each value as text beside its bar, since the panels have few bars
        for k, (v, text) in enumerate(zip(values, texts, strict=True)):
            # place the text just right of the bar (or at zero if the bar is negative), vertically centred on it
            ax.text(
                max(v, 0) + 0.02 * (xlim[1] - xlim[0]),
                k,
                text,
                va="center",
                color=INK,
                fontsize=8,
            )
    # put the first setting at the top
    axes[0, 0].invert_yaxis()
    # overall title with the scenario name
    fig.suptitle(
        f"Fixed part of the coherent ranking ({_scenario(model)})",
        y=1.08,
        fontweight="bold",
    )
    # return the figure
    return fig


def _figure(rows: int, series: int) -> tuple[plt.Figure, plt.Axes]:
    """Figure sized for one row per expert with one sub-row per series.

    >>> fig, ax = _figure(2, 3); fig.get_size_inches().round(2).tolist(); plt.close(fig)
    [6.4, 2.02]

    :param rows: number of experts
    :param series: number of methods
    :returns: figure and axes
    """
    # create the figure, taller for more experts and for more methods
    return plt.subplots(figsize=(6.4, 0.9 + rows * (0.2 + 0.12 * series)))


def _dot_whisker(ax: plt.Axes, names: list[str], series: Mapping[str, tuple[np.ndarray, ...]]) -> None:
    """One row per expert, one sub-row per method: a dot at the value and a whisker over its range.

    >>> fig, ax = plt.subplots(); one = np.array([0.6, 0.4])
    >>> _dot_whisker(ax, ["A", "B"], {"max-normalized": (one, one, one)}); [t.get_text() for t in ax.get_yticklabels()]
    ['A', 'B']
    >>> plt.close(fig)

    :param ax: target axes
    :param names: expert names
    :param series: method -> (values, lower ends, upper ends)
    """
    # one row per expert, and vertical offsets that spread the methods inside each row
    rows, offsets = np.arange(len(names)), np.linspace(-0.3, 0.3, len(series))
    # draw the methods one after the other, each on its own sub-row
    for off, (method, (value, low, high)) in zip(offsets, series.items(), strict=True):
        # colour and marker of this method
        color, marker = STYLE[method]
        # whisker: a horizontal line from the low end to the high end
        ax.hlines(rows + off, low, high, color=color, lw=2)
        # dot at the value, with a thin white edge so that it stands out over the whisker
        ax.plot(
            value,
            rows + off,
            marker,
            color=color,
            ms=6,
            mec="white",
            mew=0.8,
            ls="none",
            label=LABELS[method],
        )
    # label the rows with the expert names
    ax.set_yticks(rows, names)
    # first expert at the top
    ax.invert_yaxis()
    # no horizontal grid lines
    ax.grid(axis="y", visible=False)
    # legend to the right, one entry per method
    ax.legend(**RIGHT)


def _names(model: Model) -> list[str]:
    """Expert names.

    >>> from cpweights.model import load_model; m = load_model("examples/human_only.json")
    >>> _names(m)
    ['B1', 'B2', 'B3', 'B4']

    :param model: the model
    :returns: names in model order
    """
    # expert names in the order of the model
    return [x["name"] for x in model.experts]


def _scenario(model: Model) -> str:
    """Scenario name for titles.

    >>> from cpweights.model import load_model
    >>> _scenario(load_model("examples/human_only.json")), _scenario(load_model("examples/ai_only.json"))
    ('human only', 'AI only')

    :param model: the model
    :returns: the name with spaces, "AI" in upper case
    """
    # words of the scenario name, with 'ai' written as 'AI'
    return " ".join("AI" if w == "ai" else w for w in model.name.split("_"))


def memberships(rows: list[Mapping[str, list[float]]], sigmas: list[float]) -> plt.Figure:
    """Degrees of the measurement-error terms against the score, one row per term set and one panel per sigma.

    The reference triangles, dashed, peak at the lower end of the first interval, at the midpoint of each inner
    interval and at the upper end of the last one, so neighbouring triangles cross at the interval boundaries.

    >>> three = {"low": [0.0, 0.25], "medium": [0.25, 0.75], "high": [0.75, 1.0]}
    >>> fig = memberships([three], [0.1]); fig.axes[0].get_ylabel(); plt.close(fig)
    'Degree, 3 terms'

    :param rows: for each row, the interval ``[a, b]`` of the true value for each term, lowest term first
    :param sigmas: standard deviations of the measurement error, one panel each
    :returns: the figure
    """
    # scores on a fine grid
    x: np.ndarray = np.linspace(0.0, 1.0, 401)
    # one row per term set and one panel per sigma, sharing the vertical axis
    fig, axes = plt.subplots(
        len(rows), len(sigmas), figsize=(3.3 * len(sigmas), 2.8 * len(rows)), sharey=True, squeeze=False
    )
    # fill each row
    for row, terms in zip(axes, rows):
        # intervals in term order
        bounds: list[list[float]] = list(terms.values())
        # peak of each reference triangle: ends for the outer terms, midpoints for the inner ones
        peaks: list[float] = [bounds[0][0], *((a + b) / 2 for a, b in bounds[1:-1]), bounds[-1][1]]
        # each triangle rises from the previous peak and falls to the next one
        triangles: list[list[float]] = [
            [peaks[max(k - 1, 0)], peaks[k], peaks[min(k + 1, len(peaks) - 1)]] for k in range(len(peaks))
        ]
        # fill each panel of the row
        for ax, sigma in zip(row, sigmas):
            # one colour per term, by name
            for (name, interval), triangle in zip(terms.items(), triangles):
                # colour of the term, the same in every row
                color: str = DEFAULTS["term_colors"][name]
                # reference triangle, thin and dashed
                ax.plot(x, [membership(v, triangle) for v in x], color=color, lw=1, ls="--", alpha=0.6)
                # degree from the measurement error
                ax.plot(x, [membership(v, interval, sigma) for v in x], color=color, lw=2, label=camel(name))
            # panel title with the error size
            ax.set_title(rf"$\sigma={sigma:g}$")
            # score on the horizontal axis
            ax.set_xlabel("Score $x$")
        # degree on the vertical axis of the first panel, with the number of terms
        row[0].set_ylabel(f"Degree, {len(terms)} terms")
        # legend entries of the terms
        handles, labels = row[0].get_legend_handles_labels()
        # one more entry for the dashed triangles
        handles.append(plt.Line2D([], [], color=MUTED, lw=1, ls="--"))
        # its label
        labels.append("triangular")
        # legend of the row, right of its last panel
        row[-1].legend(handles, labels, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    # tight layout
    fig.tight_layout()
    # return the figure
    return fig


def main(argv: list[str] | None = None) -> None:
    """Write the membership figure of a rule base: ``python -m cpweights.plots RULEBASE OUT``.

    :param argv: command-line arguments, for tests
    """
    # local imports used only by the command line
    import argparse
    import json

    # parser with the rule base and the output file
    parser = argparse.ArgumentParser(description="Membership figure of the input term sets of a rule base.")
    # rule base with two-point variables
    parser.add_argument("rulebase", type=Path)
    # output image
    parser.add_argument("out", type=Path)
    # read the arguments
    args = parser.parse_args(argv)
    # term sets of the variables, each distinct set once, fewest terms first
    sets: list[dict[str, list[float]]] = []
    # scan the variables in file order
    for terms in json.loads(args.rulebase.read_text())["variables"].values():
        # keep a term set not seen before
        if terms not in sets:
            # new row of the figure
            sets.append(terms)
    # draw one row per term set with the default sigmas
    fig: plt.Figure = memberships(sorted(sets, key=len), DEFAULTS["membership_sigmas"])
    # save and close
    fig.savefig(args.out)
    # free the memory
    plt.close(fig)


if __name__ == "__main__":
    # run the command line
    main()

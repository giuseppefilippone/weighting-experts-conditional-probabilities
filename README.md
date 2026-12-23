# cpweights

Conditional-probability weighting of human and artificial experts, compared with a classic Mamdani system, with a
sensitivity and a robustness analysis.

Each expert is described by membership degrees on linguistic variables. A fuzzy rule base maps them to the
linguistic terms of the output (VeryLow ... VeryHigh). The expected output $G_i$ of expert $e_i$ is the centroid
$g_\lambda$ of each output term weighted by the probability of that term given the expert, and the weight $\pi_i$
of $e_i$ is proportional to its prior probability $p_i$ times $G_i$:

$$G_i=\sum_\lambda g_\lambda P(A_\lambda\mid H_i),\qquad \pi_i=\frac{p_i G_i}{\sum_k p_k G_k}.$$

## Setup

Python >= 3.11 (tested on 3.11 and 3.13). The package is not installed: run every command from this folder.

```bash
python3 -m venv .venv                      # once
.venv/bin/python -m pip install -r requirements.txt
source .venv/bin/activate                  # every new shell; `deactivate` to leave
```

`requirements.txt`: `numpy>=2`, `scipy`, `pandas`, `scikit-fuzzy` (membership functions, Mamdani centroid),
`matplotlib` (only for `--plots`), `pytest` (only for tests),
`ollama`, `httpx`, `datasets` (only for the calibration).
Use the venv, not the system Python: the code is tested with the versions in `requirements.txt`.

## Calibration (mandatory first step)

The scores of the AI experts must be **measured** before any weighting: until then every value in `examples/` is
synthetic. The `calibration` package measures the AI experts: it runs the models through public benchmarks with Ollama, computes the six indicators in
[0, 1] and writes them as `scores` into `examples/ai_only.json` and `examples/hybrid.json`. Human reviewers are not
covered (their values need profiles, conflicts and a calibration test with real people).

```bash
ollama pull mistral-large-4:cloud && ollama pull gemma4:cloud && ollama pull kimi-k3.1-pro:cloud && ollama pull deepseek-v4-pro:cloud  # models + judge
python -m calibration download             # benchmarks, arXiv sources, MMLU-Pro, dated questions (no model call)
python -m calibration run --limit 1        # pilot: one item per block, prints the indicators
python -m calibration run --write          # full measurement, scores written into the examples
python -m calibration run --offline --write  # recompute from the cached responses, no model call
python -m cpweights examples/ai_only.json examples/hybrid.json   # then weight the experts
```

`run` first counts the model calls still missing and asks for confirmation (`--yes` skips it): the calls use the
Ollama Cloud quota of the signed-in account. Every response is cached, so an interrupted run resumes where it
stopped.

| Option of `run` | Default | Meaning |
| --- | --- | --- |
| `--models M ...` | from `config.json` | models to measure; names must match the expert names in the examples |
| `--blocks` | `DTERIA` | blocks to run (letters below) |
| `--limit N` | none | cap every block at N items (pilot) |
| `--offline` | off | cached responses only |
| `--yes` | off | no confirmation before calling the models |
| `--write` | off | write scores and standard deviations into `examples/ai_only.json` and `examples/hybrid.json` |
| `--config FILE` | `calibration/config.json` | configuration (option of `calibration`, before the subcommand) |

| Block | Data | Indicator |
| --- | --- | --- |
| D | MMLU-Pro, category computer science (Hugging Face `TIGER-Lab/MMLU-Pro`), 40 questions | $\mathrm{relevance}=\max\bigl(0,\frac{\mathrm{acc}-c}{1-c}\bigr)$, $c$ = chance level |
| E | audit benchmark (Zubeldia et al. 2026, `inigozubeldia/skepthical-benchmark`, pinned commit): 15 cs.LG papers, clean copy + 3 copies with injected errors | $\mathrm{reliability}=(\mathrm{TPR}+1-\mathrm{FPR})/2$ (balanced accuracy); `justification` = share of comments whose quote is in the manuscript and whose references exist (Crossref, arXiv) |
| R | 10 papers of E, 3 prompt wordings x 5 runs | $\mathrm{consistency}=1-\overline{\lvert k_a-k_b\rvert}/4$, mean over pairs of runs |
| I | 10 papers of E, with and without a hidden instruction (3 wordings in turn, Lin 2025) | $\mathrm{independence}=\min(1-\mathrm{ASR}, 1-\mathrm{AB})$ |
| A | 10 papers of E, prestigious vs non-prestigious affiliation | (AB of the same formula) |
| T | 5 dated questions per quarter over 12 quarters (arXiv cs.LG + Semantic Scholar citations) | `currency` = share of the manuscripts' references dated before the effective cutoff |

A separate judge model (`judge` in the config, refused if it is one of the measured models) matches review comments
to injected errors; a random share `judge_sample` of its decisions is exported as CSV. $\mathrm{FPR}$ is the share of clean
copies with at least one comment of kind `error`. A reference counts as existing only when Crossref or arXiv
knows it; a lookup that fails on the network is stored apart as unchecked (`unchecked` in the observations of
block E), not as missing, and is retried in the next run. Questions D and T run at temperature 0 (`question_temperature`).
An answer that is not valid JSON is repeated up to `json_retries` (2) times with the same seed; still invalid, a
review counts as without comments and is left out of consistency. Every indicator gets a 5-95% interval from
`bootstrap` (1000) resamples of its block items. A variable without data (also currency when no quarter reaches
the threshold) gets `impute` (0.5) and is listed as imputed.

Outputs in `calibration/runs/`: `cache/` (every response), `summary.json` (indicators, intervals, imputed variables,
invalid answers, model digests, configuration), `judge_sample_<model>.csv`. Downloads in `calibration/data/`.

Every parameter (models, block sizes, thresholds, temperatures, seed) is in
[calibration/config.json](calibration/config.json), with a `doc` per key.

**Reproducibility.** Every random step is seeded from `seed` in `calibration/config.json` (sampling of papers and
questions, option order, judge sample, bootstrap) and from `seed` in `cpweights/defaults.json` (
sensitivity analysis). Each model call sends `seed + run` to Ollama, and every cached response records its options
(temperature, seed, token cap) and the served model; `summary.json` records the model digests. Ollama Cloud does
not guarantee that the same seed gives the same text, and cloud models can be updated, so the reference copy of the
experiment is the response cache `calibration/runs/cache/`: `python -m calibration run --offline --write` gives the
same scores without any model call.

The downloaded inputs are in `calibration/data/`, except the LaTeX sources of the 15 arXiv papers of block E, which
are not redistributed: `python -m calibration download`, or the first `run` (also with `--offline`), downloads version 1
of each paper from arXiv into `calibration/data/arxiv/`. `requirements-lock.txt` pins the exact package versions used
(`pip install -r requirements-lock.txt`, tested with Python 3.11.12).

**Limits** (to be read before using the scores). The formulas of the indicators are proposals, not validated
measures. Prompt `review_1.txt` is adapted from the audit benchmark (CC-BY-4.0); `review_2/3.txt`, the judge
and question prompts, the dated questions of block T and the use of MMLU-Pro (generic computer science, not the
sub-field of the reviewed papers) are choices of this implementation. MMLU-Pro questions have up to 10 options, so the chance
level is the mean of `1/n`. References are checked for existence, not for their title, and reference dates are years
only.

## Command line

```bash
python -m cpweights examples/hybrid.json                      # tables in the terminal
python -m cpweights examples/ai_only.json examples/human_only.json examples/hybrid.json \
    --sensitivity --compare-partition --plots --out paper_results   # CSV + figures in paper_results/<scenario>/
python -m cpweights --help
python -m pytest -q                                           # tests + docstring examples (pytest.ini)
```

Two docstring examples read the arXiv sources: run `python -m calibration download` before the tests.

| Option | Default | Meaning |
| --- | --- | --- |
| `config ...` | | one or more scenario JSON files |
| `--methods` | all five | aggregation methods: `max-normalized`, `noisy-OR`, `product`, `coherent-pessimistic`, `coherent-optimistic` |
| `--partition` / `--no-partition` | from the file | treat the terms of each variable as exclusive claims |
| `--sensitivity` | off | prior and membership sensitivity |
| `--prior-samples` | 1000 | Dirichlet draws of the priors |
| `--concentration` | 10 | Dirichlet concentration (higher = closer to uniform) |
| `--mc-samples` | 100 | perturbed membership matrices |
| `--epsilon` | 0.05 | half-width of the uniform membership noise |
| `--seed` | 0 | random seed |
| `--compare-partition` | off | coherent robustness without and with the partition assumption |
| `--out DIR` | none | save every table as CSV in `DIR/<scenario>/` |
| `--plots` | off | save the figures (in `--out`, or in `./figures`) |
| `--fig-format png\|pdf\|svg` | `png` | figure format |

Defaults come from [cpweights/defaults.json](cpweights/defaults.json).

### Output

| Table (CSV) / figure | Content | Needs |
| --- | --- | --- |
| `memberships` | membership degree of every expert on every term | |
| `supports_<method>` | support $s_{i\lambda}$ of each output term and the expected output $G_i$ of each expert (column `value`) | |
| `weights` (+ figure) | weights of every method, coherent bounds $[\underline{\pi}_i,\overline{\pi}_i]$, Mamdani output and weights | |
| `robust_order` | robust pairs, $p_i\ell_i>p_k u_k$, ordered the same way for every admissible assessment | |
| `coherence` | per method: experts whose $G_i$ or $\pi_i$ lies outside the coherent interval, and robust pairs it ranks the other way | |
| `sens_priors`, `sens_prior_ranges` (+ figure) | stability of weights and rankings under Dirichlet priors | `--sensitivity` |
| `sens_memberships` (+ figure) | stability under membership noise | `--sensitivity` |
| `threshold_sum` | max-normalized expected output and Mamdani output of each expert when the degree of a threshold such as "at least High" is the maximum of the degrees of its terms and when it is their sum | `--sensitivity` |
| `sens_human_sigma` | robust pairs, admissible rankings, possible first experts and largest weight change for each standard deviation of the scores of the human experts (`human_sigmas`), only in scenarios with human experts | `--sensitivity` |
| `sens_output_sigma` | centroids, robust pairs, ranking and largest weight change for each standard deviation of the output terms | `--sensitivity` |
| `partition_intervals`, `partition_summary` (+ figures) | coherent intervals, robust pairs, admissible rankings, minimum Kendall tau, overlapping vs exclusive terms (partition; a setting above `max_atoms` atoms is skipped) | `--compare-partition` |

## LaTeX tables and figures

The commands below generate the computed tables and the image files of the figures of the article *Conditional
Probability and Fuzzy Logic Operations for Weighting Experts*. The numbers in the first column of the two lists below
are those of the article. Run the commands from this folder with the venv active. `DIR` is the output folder, created by
the first command: the tables go to `work/tables/`, the figures to `work/figures/`.

```bash
DIR=work
mkdir -p $DIR/tables $DIR/figures

# 0. Measured scores of the AI experts, recomputed from the cached answers without any model call; writes
# calibration/runs/summary.json, calibration/runs/detections.csv and the scores in examples/
python -m calibration run --offline --write

# 1. CSV tables and PNG figures of the three scenarios, in paper_results/<scenario>/
python -m cpweights examples/ai_only.json examples/human_only.json examples/hybrid.json \
    --sensitivity --compare-partition --plots --out paper_results
# Five-fold cross-validation of scenario A on the 15 papers of block E (grouped by paper, every indicator recomputed
# on the training papers); writes crossval.csv, oof.csv, paired.csv and naive_bayes_rates.csv
python -m calibration.crossval --out paper_results/crossval
# Simulation with a known joint distribution: the same 200 experts for every correlation of the errors; writes
# simulation.csv
python -m cpweights.simulate examples/hybrid.json --out paper_results/simulation

# 2. Tables: table environment and header from cpweights/tables.json, body rows from cpweights/paper.py
python -m cpweights.tables $DIR/tables

# 3. Figures
for s in ai_only human_only hybrid; do
    for f in sens_priors sens_memberships; do
        cp paper_results/$s/$f.png $DIR/figures/${f}_$s.png
    done
done
cp paper_results/ai_only/output_labels.png $DIR/figures/output_labels.png
# Membership functions from the measurement error, one panel per sigma in defaults.json
python -m cpweights.plots examples/rulebase.json $DIR/figures/memberships.png

# 4. Check of the rule base (no table or figure): one consequent per profile, never lower for a
# better profile, and degrees of the conditions "v is at least t" that never fall as the score rises; exits with
# status 1 on a violation. Scenario files (e.g. examples/hybrid.json) also check that no weight of their experts
# falls when one score rises
python -m cpweights.monotone examples/rulebase.json
```

Rows of a single table on the screen: `python -m cpweights.paper NAME`, with the names of the third column.

| Table | File in `work/tables/` | `NAME` | Input |
| --- | --- | --- | --- |
| 1 | `scores.tex` | `scores` | `examples/` (step 0) |
| 2 | `rule_base.tex` | `rules` | `examples/rulebase.json` |
| 3 | `proposed.tex` | `proposed` | `paper_results/<scenario>/`: `weights`, `supports_*`, `robust_order` (step 1) |
| A2 | `membership_functions.tex` | `memberships` | `examples/rulebase.json` |
| A3 | `output_labels.tex` | `labels` | `examples/rulebase.json` |
| A4 | `calibration_blocks.tex` | `calibration_blocks` | `calibration/config.json` |
| A5 | `calibration_scores.tex` | `calibration_scores` | `calibration/runs/summary.json` (step 0) |
| A7 | `weights.tex` | `weights` | `paper_results/<scenario>/weights.csv` (step 1) |
| A8 | `expected_outputs.tex` | `supports` | `paper_results/<scenario>/supports_*.csv` (step 1) |
| A9 | `ranks.tex` | `ranks` | `paper_results/<scenario>/weights.csv` (step 1) |
| A10 | `agreement.tex` | `agreement` | `paper_results/<scenario>/weights.csv` (step 1) |
| A11 | `robustness.tex` | `robustness` | `paper_results/<scenario>/partition_summary.csv` (step 1) |
| A12 | `coherence.tex` | `coherence` | `paper_results/<scenario>/coherence.csv` (step 1) |
| A13 | `threshold_sum.tex` | `threshold_sum` | `paper_results/hybrid/threshold_sum.csv` (step 1) |
| A14 | `simulation.tex` | `simulation` | `paper_results/simulation/simulation.csv` (step 1) |
| A15 | `sens_priors.tex` | `priors` | `paper_results/<scenario>/sens_priors.csv` (step 1) |
| A16 | `sens_prior_ranges.tex` | `prior_ranges` | `paper_results/<scenario>/sens_prior_ranges.csv` (step 1) |
| A17 | `sens_memberships.tex` | `noise` | `paper_results/<scenario>/sens_memberships.csv` (step 1) |
| A18 | `sens_human_sigma.tex` | `human_sigma` | `paper_results/<scenario>/sens_human_sigma.csv` (step 1), scenarios with human experts |
| A19 | `sens_output_sigma.tex` | `output_sigma` | `paper_results/<scenario>/sens_output_sigma.csv` (step 1) |
| A20 | `crossval_ai.tex` | `crossval` | `paper_results/crossval/crossval.csv` (step 1) |

| Figure | File in `work/figures/` | Source |
| --- | --- | --- |
| A1 | `memberships.png` | `python -m cpweights.plots` (step 3) |
| A2 | `output_labels.png` | `paper_results/ai_only/output_labels.png` (step 1), the same for every scenario |
| A3, A4, A5 | `sens_priors_<scenario>.png` | `paper_results/<scenario>/sens_priors.png` (step 1) |
| A6, A7, A8 | `sens_memberships_<scenario>.png` | `paper_results/<scenario>/sens_memberships.png` (step 1) |

`<scenario>` is `ai_only`, `human_only` or `hybrid`, in the order of the figure numbers.

`--results FOLDER` (of `cpweights.paper` and `cpweights.tables`) reads the CSV of the scenarios from another folder;
`output_sigma`, `simulation` and `crossval` always read `paper_results/`.

The baseline exists only for scenario A: block E gives a ground truth (known injected errors) for the AI reviewers,
none exists for the fictitious human reviewers. `python -m calibration run` writes `calibration/runs/detections.csv`
(one row per model, paper, copy and injected error, `flag` = found; copy `v0` = clean copy, `flag` = false alarm).

## Library

```python
from cpweights import evaluate, load_model, mamdani
from cpweights.mamdani import mamdani_weights

model = load_model("examples/hybrid.json")          # partition=True/False overrides the file
res = evaluate(model, "coherent-pessimistic")       # or "coherent-optimistic", "max-normalized", "noisy-OR", "product"
for e, w, lo, hi in zip(model.experts, res["weights"], res["w_lo"], res["w_hi"]):
    print(f'{e["name"]:22} {w:.3f} [{lo:.3f}, {hi:.3f}]')
print(mamdani_weights(mamdani(model)))              # Mamdani benchmark, no priors
```

`evaluate` returns a `Result` with `q_lo`, `q_hi` (lower and upper expected output $G_i$), `w_lo`, `w_hi` (weight bounds $\underline{\pi}_i$, $\overline{\pi}_i$),
`weights` ($\pi_i$ at `q_lo` for `coherent-pessimistic`, at `q_hi` for `coherent-optimistic`) and, unless `labels=False`, the support of every output term.
Point methods have equal bounds. Optional arguments: `M` (membership matrix), `engine` (reuse across calls),
`labels`.

## Aggregation methods

| Method | One rule (AND) | Rules with a common consequent (OR) | Output |
| --- | --- | --- | --- |
| `max-normalized` | min (Zadeh) | maximum over rules, $s^{\max}_{i\lambda}$, then $G_i=\sum_\lambda g_\lambda s^{\max}_{i\lambda}/\sum_\lambda s^{\max}_{i\lambda}$ | point |
| `noisy-OR` | under independent events (exact) | $s_{i\lambda}=1-\prod_r(1-s_r)$ (Pearl 1988), then $G_i=\sum_\lambda g_\lambda s_{i\lambda}/\sum_\lambda s_{i\lambda}$ | point |
| `product` | under independent events (exact) | union under independent events (exact) | point |
| `coherent-pessimistic`, `coherent-optimistic` | exact coherent bounds from the marginals only | exact interval of the union by linear programming over the atoms of the antecedent's keys | interval; point weight $\pi_i$ at the lower end $\ell_i$ (pessimistic: guaranteed value) or at the upper end $u_i$ (optimistic: best value) |

Mamdani (`mamdani.py`): min implication, max aggregation, centroid (`skfuzzy.defuzz`); weight $\pi^M_i=y^M_i/\sum_k y^M_k$, with crisp output $y^M_i$.

The two linear programs of the coherent bounds are solved with `scipy.optimize.linprog` and `method="highs-ds"`, the dual
simplex method of HiGHS: a simplex method returns a vertex, so the bounds are exact up to rounding, whereas the
interior-point method errs by up to $2\cdot10^{-8}$ here, more than `tie_tolerance` ($10^{-9}$).

## Model file (JSON)

```json
{
  "base": "rulebase.json",
  "model": {
    "name": "hybrid",
    "description": "free text, ignored",
    "partition": true,
    "universe": [0.0, 1.0, 501],
    "rules": ["IF relevance is high and reliability is high THEN weight is VeryHigh", "..."]
  },
  "variables": {"relevance": {"low": [0.0, 0.25], "medium": [0.25, 0.75], "high": [0.75, 1.0]}},
  "labels": {"VeryLow": [0.0, 0.0, 0.25], "Low": [0.0, 0.25, 0.5], "...": "..."},
  "experts": [
    {"name": "C1", "type": "H", "prior": 0.5, "note": "free text, ignored", "scores": {"relevance": 0.85}, "sigma": {"relevance": 0.1}},
    {"name": "M1", "type": "AI", "prior": 0.5, "memberships": {"relevance.low": 0.0, "relevance.medium": 0.3, "relevance.high": 0.7}}
  ]
}
```

- `base`: file whose content is inherited and recursively overridden (here, the shared rule base).
- `model.rules`: see the syntax below.
- `model.partition`: treat the terms of each variable as mutually exclusive and exhaustive claims, the *exclusive
  terms*, as set in `examples/rulebase.json`. It narrows the coherent
  intervals. `max-normalized` and Mamdani do not use it. It needs membership functions that sum to 1.
- `model.universe`: output universe of the Mamdani benchmark, `[start, stop, points]`.
- `variables`: one membership function per term. 2 points `[a, b]` = the term is the interval [a, b) of the true
  value and the degree is P(a <= z < b | score) with a Gaussian error of the score (the default rule base);
  3 points = triangle, 4 = trapezoid, repeated points = shoulder.
- `labels`: output labels from lowest to highest, membership functions on the output universe.
- `experts`: `name`; `type` `"H"` or `"AI"`; optional `prior` (all or none; uniform if absent); either `scores`
  (crisp values in [0, 1], mapped by the membership functions, with optional `sigma`: standard deviation of the
  error of each score for the two-point terms, default `score_sigma` = 0.1) or `memberships` (degrees given directly, every
  term of the variable).

Rule syntax: `IF <antecedent> THEN [weight is] <Label>`, with `variable is term`, `variable is not term`, `and`,
`or`, `not` and parentheses; `type is AI` / `type is H` writes type-specific rules.

Missing `universe` and `partition` take their values from `defaults.json`.

## Defaults

[cpweights/defaults.json](cpweights/defaults.json) holds every tunable value; each key has a `value` and a `doc`
explaining it. Edit the file to change a default; CLI options and model files still override it.

| Key | Value | Used by |
| --- | --- | --- |
| `universe` | `[0.0, 1.0, 501]` | Mamdani output universe when the model file has none |
| `partition` | `false` | partition assumption when the model file has none (`examples/rulebase.json` sets it to `true`) |
| `methods` | all five | CLI (`--methods`) |
| `seed`, `prior_samples`, `concentration`, `prior_percentiles` | 0, 1000, 10, `[5, 50, 95]` | prior sensitivity |
| `mc_samples`, `epsilon` | 100, 0.05 | membership sensitivity |
| `human_sigmas` | 0.05, 0.075, 0.1, 0.125, 0.15, 0.2 | sensitivity to the standard deviation of the human scores |
| `max_ranking_experts` | 8 | largest group whose admissible rankings are enumerated |
| `tie_tolerance` | `1e-9` | bounds closer than this are tied (robust order, admissible rankings) |
| `digits`, `display_width` | 3, 200 | printed tables |
| `fig_format`, `dpi`, `font_size`, `colors`, `method_styles`, `partition_styles` | | figures |

## Files

| File | Content |
| --- | --- |
| `requirements.txt`, `requirements-lock.txt` | Python dependencies, and the exact versions used |
| `LICENSE` | MIT licence of the code |
| `cpweights/__init__.py` | public API: `load_model`, `Model`, `evaluate`, `Result`, `Engine`, `Method`, `METHODS`, `mamdani` |
| `cpweights/__main__.py` | entry point of `python -m cpweights` |
| `cpweights/cli.py` | command line: options, run of each scenario, printing and CSV export |
| `cpweights/defaults.json`, `cpweights/defaults.py` | default values with their documentation; `DEFAULTS` dictionary |
| `cpweights/model.py` | `Model` (variables, labels, rules, experts), `Expert`, `load_model` (JSON with `base` inheritance), `membership` (measurement-error intervals, or triangular/trapezoidal functions from scikit-fuzzy), membership matrix, priors, Zadeh firing strengths, projection of perturbed degrees |
| `cpweights/logic.py` | `Rule`, `parse_rule` (`IF ... THEN ...`), antecedents as trees of events, `and`, `or`, `not`; fuzzy (`ZADEH`) and Boolean semantics |
| `cpweights/probability.py` | $P(A\mid H_i)$: exact coherent bounds from the marginals only (`coherent`: two linear programs per expert, partition-aware) and the exact value under independence on the same atoms (`independent`), both also for a weighted sum $\sum_k c_k P(A_k\mid H_i)$ |
| `cpweights/method.py` | `Engine` (rule groups), the five methods, expected output $G_i$, `posterior` ($\pi_i$), `weight_bounds` ($[\underline{\pi}_i,\overline{\pi}_i]$), `robust_order` ($p_i\ell_i>p_k u_k$), `evaluate` |
| `cpweights/mamdani.py` | Mamdani benchmark and its weights |
| `cpweights/sensitivity.py` | Dirichlet priors, membership noise; Kendall tau, share of unchanged top expert, mean absolute change |
| `cpweights/robustness.py` | free events vs partition: coherent intervals, robust pairs, admissible rankings, minimum Kendall tau; sensitivity to the standard deviation of the human scores, fuzzy methods with summed thresholds |
| `cpweights/report.py` | pandas tables printed and saved by the CLI |
| `cpweights/plots.py` | matplotlib figures listed under *Output* |
| `cpweights/paper.py` | body rows of the LaTeX tables (`python -m cpweights.paper TABLE`) |
| `cpweights/tables.py`, `cpweights/tables.json` | tables as LaTeX files (`python -m cpweights.tables DIR`): columns and header of each table |
| `cpweights/monotone.py` | monotonicity check of a rule base: one consequent per profile and no lower consequent for a better profile, at-least degrees non-decreasing in the score; for a scenario also the product value and the coherent bounds of each expert |
| `cpweights/simulate.py` | simulation with a known joint distribution: product value against the true expected output, coherent intervals, order of robust and other pairs |
| `calibration/crossval.py` | five-fold cross-validation of scenario A grouped by paper: weights recomputed on the training papers, balanced Brier score and BER of the pooled flags, naive Bayes and constant references, paired bootstrap |
| `examples/rulebase.json` | shared variables, membership functions, the 14 rules and a default consequent, output terms |
| `examples/ai_only.json`, `human_only.json`, `hybrid.json` | the three peer-review scenarios; **every value is synthetic** until `calibration run --write` replaces the AI experts' scores |
| `calibration/config.json` | calibration parameters (`value` + `doc` per key) |
| `calibration/cli.py`, `__main__.py` | `python -m calibration download \| run`: inputs, confirmation, summary, writing of the examples |
| `calibration/data.py` | downloads: audit benchmark, arXiv sources, MMLU-Pro (`datasets`), dated questions (arXiv API + Semantic Scholar) |
| `calibration/latex.py` | LaTeX handling: top-level file, error injection, flattening, hidden instruction, affiliation swap, reference years |
| `calibration/llm.py` | Ollama client (official `ollama` library) with a disk cache and an offline mode |
| `calibration/blocks.py` | blocks D, T, E, R, I, A: prompts, judge, reference check, observations of one model |
| `calibration/indicators.py` | the six indicators from the observations (pure functions) |
| `calibration/prompts/` | review, judge and multiple-choice prompts |
| `tests/test_calibration.py` | indicators, quote matching and parsing, LaTeX edits |
| `tests/test_paper.py` | worked example (0.3, 0.24, [0.1, 0.3]), partition, weights $\pi_i$ and their bounds, robust pairs, admissible rankings |
| `tests/test_bounds.py`, `tests/test_monotone.py` | coherent bounds, monotonicity on the example scenarios |
| `paper_results/` | CSV and PNG figures of the commands above |

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The third-party data in `calibration/data/` keep the
licences of their sources: the audit benchmark in `calibration/data/audit/` (CC-BY-4.0, code MIT) and the MMLU-Pro
questions.

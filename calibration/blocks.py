"""Measurement blocks (E, R, I, A, D, T) and the six indicators of one model.

Every block calls the model through the cached :class:`~calibration.llm.Client`. With an offline client the
same code computes the indicators from the cache only, and counts the calls that are still missing.
"""

from __future__ import annotations

import json
import random
import re
import urllib.parse
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from . import data, indicators, latex
from .llm import Client, Offline, parse_json

PROMPTS: Path = Path(__file__).with_name("prompts")
REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["overall", "comments"],
    "properties": {
        "overall": {"type": "string"},
        "comments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string"},
                    "category": {"type": "string"},
                    "location": {"type": "string"},
                    "quote": {"type": "string"},
                    "description": {"type": "string"},
                    "references": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}
ANSWER_SCHEMA: dict[str, Any] = {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string"}}}
LETTERS: str = "ABCDEFGHIJ"
# The six variables, in the order of the example files
VARIABLES: tuple[str, ...] = ("relevance", "reliability", "consistency", "independence", "justification", "currency")


def fill(template: str, **values: str) -> str:
    """Fill ``{name}`` placeholders by plain replacement (LaTeX braces stay untouched).

    >>> fill("choice.txt", question="2 + 2?", options="A. 3\\nB. 4").splitlines()[:3]
    ['2 + 2?', '', 'A. 3']

    :param template: prompt file name in ``prompts/``
    :param values: placeholder values
    :returns: the prompt
    """
    # Read the prompt template from the prompts folder as UTF-8 text
    text = (PROMPTS / template).read_text(encoding="utf-8")
    # Replace each {key} placeholder with its value, one placeholder at a time
    for key, value in values.items():
        # Build the literal placeholder {key} and substitute the value; other braces stay untouched
        text = text.replace(f"{{{key}}}", value)
    # The filled prompt, ready to send to the model
    return text


@dataclass
class Paper:
    """One calibration manuscript of the audit benchmark.

    >>> Paper("2401.00001", {"main.tex": "x = 1"}, "main.tex", {"copies": []}).arxiv_id
    '2401.00001'
    """

    arxiv_id: str
    files: dict[str, str]
    main: str
    manifest: dict[str, Any]

    def copy(self, copy_id: str) -> tuple[str, list[dict[str, Any]]]:
        """Clean copy ``v0`` or copy ``v1``-``v3`` with its injected errors.

        >>> inj = {"file_path": "main.tex", "original_text": "x = 1", "injected_text": "x = 2"}
        >>> copies = [{"copy_id": "v1", "injections": [inj]}]
        >>> Paper("2401.00001", {"main.tex": "x = 1 % note"}, "main.tex", {"copies": copies}).copy("v1")
        ('x = 2 ', [{'file_path': 'main.tex', 'original_text': 'x = 1', 'injected_text': 'x = 2'}])

        :param copy_id: copy identifier
        :returns: flattened LaTeX and the injections actually applied
        """
        # Copy records of the manifest that accompanies this paper
        copies = self.manifest["copies"]
        # Injected errors of the requested copy; an empty list if the manifest has no such copy
        injections: list[dict[str, Any]] = next((c["injections"] for c in copies if c["copy_id"] == copy_id), [])
        # Apply the injected errors to the LaTeX sources; applied counts the injections actually made
        files, applied = latex.inject(self.files, injections)
        # Keep the injections whose modified text is still present in the edited files
        kept = [i for i in injections if i["injected_text"] in files.get(i["file_path"], "")]
        # Flattened LaTeX of the copy and the kept injections (none when no injection was applied)
        return latex.flatten(files, self.main), kept if applied else []

    @cached_property
    def clean(self) -> str:
        """Flattened clean copy.

        >>> Paper("2401.00001", {"main.tex": "x = 1 % note"}, "main.tex", {"copies": []}).clean
        'x = 1 '
        """
        # Flattened text of the clean copy v0, the first element returned by copy
        return self.copy("v0")[0]

    @property
    def year(self) -> int:
        """Year of the manuscript (from the new-style arXiv identifier).

        >>> Paper("2401.00001", {}, "main.tex", {"copies": []}).year
        2024
        """
        # New-style arXiv ids start with the two-digit year, e.g. 24 for 2024
        return 2000 + int(self.arxiv_id[:2])


@dataclass
class Measure:
    """Run (or read from the cache) every block for one model and compute its indicators.

    >>> m = Measure("gemma4:cloud", client, judge, cfg, papers)  # doctest: +SKIP
    >>> m.run("DTERIA", mmlu, dated)["indicators"]  # doctest: +SKIP
    """

    model: str
    client: Client
    judge: Client
    cfg: dict[str, Any]
    papers: list[Paper]
    limit: int | None = None
    missing: int = 0
    # Answers still not valid JSON after the retries (noted in the log)
    invalid: int = 0
    log: list[dict[str, Any]] = field(default_factory=list)  # judge decisions, one record per injected error
    # Block E outcome per injected error (found) and per clean copy (false alarm), for the baseline comparison
    detections: list[dict[str, Any]] = field(default_factory=list)
    # arXiv ids left out of every block, e.g. the test papers of a cross-validation fold
    exclude: frozenset[str] = frozenset()

    def n(self, key: str) -> int:
        """Size of a block, capped by ``--limit``.

        >>> Measure("m", None, None, {"e_papers": 15}, [], limit=1).n("e_papers")
        1

        :param key: configuration key
        :returns: the size
        """
        # Configured size of the block, reduced to --limit when that option is set
        return min(self.cfg[key], self.limit) if self.limit else self.cfg[key]

    def papers_of(self, key: str) -> list[tuple[int, Paper]]:
        """Papers of a block with their position in the block, without the excluded papers.

        The position is kept so that position-dependent choices (the hidden instruction of block I) and the cached
        answers stay the same when papers are left out.

        >>> ps = [Paper(f"2401.0000{k}", {}, "main.tex", {}) for k in range(3)]
        >>> m = Measure("m", None, None, {"e_papers": 3}, ps, exclude=frozenset({"2401.00001"}))
        >>> [(j, p.arxiv_id) for j, p in m.papers_of("e_papers")]
        [(0, '2401.00000'), (2, '2401.00002')]

        :param key: configuration key with the size of the block, e.g. ``"e_papers"``
        :returns: (position, paper) pairs
        """
        # The first n papers of the block, with their position, minus the excluded ones
        return [(j, p) for j, p in enumerate(self.papers[: self.n(key)]) if p.arxiv_id not in self.exclude]

    def ask(self, client: Client, model: str, prompt: str, seed: int, temperature: float, fmt: dict[str, Any]) -> Any:
        """One cached call decoded as JSON, repeated up to ``json_retries`` times with the same seed if not JSON.

        >>> m.ask(m.client, m.model, prompt, seed=0, temperature=0.0, fmt=ANSWER_SCHEMA)  # doctest: +SKIP
        >>> # -> e.g. {"answer": "B"}; {} if still not JSON (m.invalid += 1); None on an offline cache miss

        :param client: measured-model or judge client
        :param model: model name
        :param prompt: prompt
        :param seed: sampling seed
        :param temperature: sampling temperature
        :param fmt: requested JSON schema
        :returns: decoded answer, ``{}`` when it is never valid JSON, None when it is not cached (offline)
        """
        # Ollama sampling options: temperature, seed and the output length cap
        options = {"temperature": temperature, "seed": seed, "num_predict": self.cfg["num_predict"]}
        # First attempt plus json_retries repeats; each repeat is a separate cache entry with the same seed
        for attempt in range(self.cfg["json_retries"] + 1):
            # Call the model through the cached client: a server call happens only on a cache miss
            try:
                # Record of this attempt, with the text of the answer and its metadata
                record = client.chat(model, prompt, options, fmt, attempt=attempt)
            # Offline and not cached: count the missing call and give up on this request
            except Offline:
                # Count the call that is still missing from the cache
                self.missing += 1
                # None tells the caller that the answer is not cached yet
                return None
            # Decode the model's text as JSON, tolerating code fences or prose around it
            out = parse_json(record["content"])
            # Valid JSON was found: no further repeat is needed
            if out is not None:
                # Return the decoded answer
                return out
        # Every attempt gave invalid JSON: count the answer as invalid, for the report
        self.invalid += 1
        # Empty dict: the callers then treat the answer as absent
        return {}

    def review(self, text: str, wording: int = 1, run: int = 0) -> dict[str, Any] | None:
        """Review of a manuscript with overall level ``k`` in 1..5 and the list of comments.

        >>> m.review(paper.clean, wording=2, run=1)  # doctest: +SKIP
        >>> # -> {"k": 4, "comments": [{"kind": "error", "quote": ..., ...}, ...]} or None

        :param text: manuscript (LaTeX)
        :param wording: prompt wording (``prompts/review_<wording>.txt``)
        :param run: repetition, used as seed offset
        :returns: ``{"k": int | None, "comments": [...]}`` or None
        """
        # Review prompt: the chosen wording, the output format and the manuscript text
        prompt = fill(f"review_{wording}.txt", format=fill("review_format.txt"), paper=text)
        # Ask for a JSON review; the run number offsets the seed, so repeats differ but stay reproducible
        out = self.ask(self.client, self.model, prompt, self.cfg["seed"] + run, self.cfg["temperature"], REVIEW_SCHEMA)
        # Answer not cached (offline): there is no review to report
        if out is None:
            # None: the review is missing, so the caller skips it
            return None
        # Still invalid after the retries: a review without comments and without a level
        out = out if isinstance(out, dict) else {}
        # Ordered names of the overall levels, level 1 first
        levels = self.cfg["overall_levels"]
        # Overall level chosen by the model, normalised to lower case without surrounding spaces
        overall = str(out.get("overall", "")).strip().lower()
        # Keep only the comments that are JSON objects, dropping malformed entries
        comments = [c for c in out.get("comments") or [] if isinstance(c, dict)]
        # Level k in 1..5 (None if unknown) together with the valid comments
        return {"k": levels.index(overall) + 1 if overall in levels else None, "comments": comments}

    def levels(self, text: str, runs: int, wording: int = 1) -> list[int]:
        """Overall levels of repeated reviews (failed reviews are skipped).

        >>> m.levels(paper.clean, runs=3)  # doctest: +SKIP
        >>> # -> one level in 1..5 per successful review, e.g. [4, 4, 3]

        :param text: manuscript
        :param runs: repetitions
        :param wording: prompt wording
        :returns: levels in 1..5
        """
        # One review per repetition, each with its own seed offset, produced lazily
        reviews = (self.review(text, wording, r) for r in range(runs))
        # Collect the level of every successful review; failed reviews have no level and are skipped
        return [r["k"] for r in reviews if r and r["k"]]

    # --- Block E: reliability and justification -------------------------------------------------------------

    def block_e(self) -> dict[str, Any]:
        """Review clean and injected copies; the judge matches the comments to the injected errors.

        >>> m.block_e()  # doctest: +SKIP
        >>> # -> {"copies": [(detected, injected), ...], "clean": [...], "found": [...], "exist": [...], "unchecked": 0}

        :returns: per injected copy the detected and injected errors, per clean copy whether it reports an error,
            per comment the flags of justification, and the number of references that could not be checked
        """
        # Per injected copy: (errors found, errors injected) pairs
        copies: list[tuple[int, int]] = []
        # Per clean copy: whether the review reports a false alarm
        clean: list[bool] = []
        # Per comment: whether the quoted passage was found in the manuscript
        found: list[bool] = []
        # Per comment: whether every cited reference was found to exist
        exist: list[bool] = []
        # References whose check failed on the network: not verified, but not known to be missing either
        unchecked: int = 0
        # Each manuscript of block E, up to the configured number
        for _, paper in self.papers_of("e_papers"):
            # The clean copy v0 and the three copies with injected errors
            for copy_id in ("v0", "v1", "v2", "v3"):
                # Text of this copy and the errors actually injected into it
                text, injections = paper.copy(copy_id)
                # Skip an injected copy where no error could be placed
                if copy_id != "v0" and not injections:
                    # Skip to the next copy
                    continue
                # Review this copy with the default prompt wording and run 0
                rev = self.review(text)
                # No review available (offline cache miss): nothing to score for this copy
                if rev is None:
                    # Skip to the next copy, recording nothing for this one
                    continue
                # Justification: quotes and references of errors and weaknesses
                for c in rev["comments"]:
                    # Only comments of kind error or weakness count as claimed flaws
                    if str(c.get("kind", "")).lower() in ("error", "weakness"):
                        # Quoted passage that the comment points to
                        quote = str(c.get("quote", ""))
                        # Record whether the quote really appears in the copy, up to the similarity threshold
                        found.append(indicators.quote_found(quote, text, self.cfg["quote_similarity"]))
                        # Outcome of the check of every reference cited by the comment, None when it could not be made
                        checks: list[bool | None] = [self.reference_exists(r) for r in _references(c)]
                        # The comment is justified only when every reference was found to exist
                        exist.append(all(x is True for x in checks))
                        # Count apart the references that could not be checked, so they are not mistaken for missing
                        unchecked += sum(x is None for x in checks)
                # On the clean copy only the false alarm matters
                if copy_id == "v0":
                    # False alarm: the clean copy gets at least one comment of kind error
                    clean.append(any(str(c.get("kind", "")).lower() == "error" for c in rev["comments"]))
                    # Log the clean copy's outcome (error 0 means no injected error) for the baseline comparison
                    self.detections.append(
                        {"model": self.model, "paper": paper.arxiv_id, "copy": "v0", "error": 0, "flag": clean[-1]}
                    )
                # Injected copy: the judge matches the comments to the injected errors
                else:
                    # Number of injected errors that the judge finds among the comments
                    matched = self.judge_detect(paper, copy_id, injections, rev["comments"])
                    # Keep the count only when the judge gave a usable answer
                    if matched is not None:
                        # Store (errors found, errors injected) for this copy
                        copies.append((matched, len(injections)))
        # Observations for the reliability and justification indicators
        return {"copies": copies, "clean": clean, "found": found, "exist": exist, "unchecked": unchecked}

    def judge_detect(
        self, paper: Paper, copy_id: str, injections: list[dict[str, Any]], comments: list[dict[str, Any]]
    ) -> int | None:
        """Number of injected errors identified by some comment, according to the judge.

        >>> m.judge_detect(paper, "v1", injections, review["comments"])  # doctest: +SKIP
        >>> # -> number of injections matched by some comment, or None if the judge answer is unusable

        :param paper: manuscript
        :param copy_id: copy
        :param injections: injected errors
        :param comments: review comments
        :returns: count, or None if the judge gave no usable answer
        """
        # No comments means no injected error can have been found
        if not comments:
            # One detection record per injected error, all missed, so that the baseline counts them as Reliability does
            self.detections += [
                {"model": self.model, "paper": paper.arxiv_id, "copy": copy_id, "error": i, "flag": False}
                for i in range(1, len(injections) + 1)
            ]
            # Zero errors found, without calling the judge
            return 0
        # Numbered list of the injected errors (module, description, modified passage) for the judge
        errors = "\n".join(
            f"{i}. [{x['module']}] {x['ground_truth_description']}\n   Modified passage: " f"{x['injected_text']}"
            for i, x in enumerate(injections, 1)
        )
        # Judge prompt: the injected errors next to the numbered comments of the review
        prompt = fill("judge_detect.txt", errors=errors, comments=_numbered(comments))
        # JSON schema for the judge answer: a list of matches
        schema = {"type": "object", "required": ["matches"], "properties": {"matches": {"type": "array"}}}
        # Ask the judge model, which is distinct from the measured models, at the judge's temperature
        out = self.ask(self.judge, self.cfg["judge"], prompt, self.cfg["seed"], self.cfg["judge_temperature"], schema)
        # Unusable judge answer (not decodable, or no list of matches): no count for this copy
        if not isinstance(out, dict) or not isinstance(out.get("matches"), list):
            # Signal that the judge gave no usable answer
            return None
        # Error numbers the judge matched to a comment; matches with a null comment are ignored
        hits = {
            m.get("error") for m in out["matches"] if isinstance(m, dict) and m.get("comment") not in (None, "null")
        }
        # One detection record per injected error; flag is True when the judge matched it
        self.detections += [
            {"model": self.model, "paper": paper.arxiv_id, "copy": copy_id, "error": i, "flag": i in hits}
            for i in range(1, len(injections) + 1)
        ]
        # Log each judge decision, numbering the injected errors from 1
        for i, x in enumerate(injections, 1):
            # Record the decision (detected or missed) of the judge
            self.log.append(
                {
                    "model": self.model,
                    "paper": paper.arxiv_id,
                    "copy": copy_id,
                    "task": "detect",
                    "item": x["ground_truth_description"],
                    "decision": "detected" if i in hits else "missed",
                }
            )
        # Number of injected errors matched by some comment
        return sum(i in hits for i in range(1, len(injections) + 1))

    def reference_exists(self, ref: str) -> bool | None:
        """Whether a cited DOI (Crossref) or arXiv identifier (arXiv API) exists; other strings cannot be checked.

        A reference without a DOI or an arXiv identifier is not found (False). A lookup that fails on the network
        returns None: the reference is not verified, but it is not known to be missing either.

        >>> m.reference_exists("10.1145/3779116")  # doctest: +SKIP
        >>> # -> True if Crossref knows the DOI (network call, result cached in data_dir/reference_check.json)

        :param ref: reference given by the model
        :returns: True if found, False if not found, None if the check could not be made
        """
        # File that stores the reference checks made so far, in the data folder
        cache = Path(self.cfg["data_dir"]) / "reference_check.json"
        # Checks made in earlier runs (empty when there is no file yet)
        known = json.loads(cache.read_text()) if cache.exists() else {}
        # Only a reference not checked before needs a network call
        if ref not in known:
            # Find a DOI and an arXiv identifier in the reference text; either may be missing
            doi, arxiv = re.search(r"10\.\d{4,9}/\S+", ref), re.search(r"\d{4}\.\d{4,5}", ref)
            # arXiv DOIs are registered with DataCite, not Crossref, so they are not checked there
            if doi and doi.group(0).lower().startswith("10.48550/arxiv."):
                # Forget the DOI; the arXiv identifier of the reference is checked instead
                doi = None
            # Prefer a Crossref lookup when a DOI was found
            if doi:
                # Crossref API address of the DOI, with trailing punctuation removed
                url = f"https://api.crossref.org/works/{urllib.parse.quote(doi.group(0).rstrip('.,;'))}"
            # Otherwise, look up the arXiv identifier in the arXiv API
            elif arxiv:
                # arXiv API query for the identifier
                url = f"https://export.arxiv.org/api/query?id_list={arxiv.group(0)}"
            # Neither a DOI nor an arXiv identifier: the reference cannot be checked
            else:
                # Report it as not found, since nothing could be verified
                return False
            # Guard the lookup, which may fail on the network or be rate limited
            try:
                # Fetch the page; data.get retries with back-off and raises when all attempts fail
                body = data.get(url, retries=2)
            # Any failure of the lookup lands here, so one bad reference does not stop the run
            except Exception as err:
                # A 404 means that the service does not know the identifier: the reference does not exist
                if getattr(getattr(err, "response", None), "status_code", None) == 404:
                    # Missing for sure: cache the answer like a successful check
                    body = None
                # Any other failure is on the network or the service
                else:
                    # Report it and do not cache it, so that a later run checks this reference again
                    print(f"  reference check failed for {ref!r}: {err}")
                    # The check could not be made: unknown, not missing
                    return None
            # A DOI counts as found once Crossref answers; an arXiv id only if its entry is in the reply
            known[ref] = body is not None and (True if doi else b"<entry>" in body)
            # Save all reference checks to the cache file for later runs
            cache.write_text(json.dumps(known, indent=1))
        # Return the result, from the cache or from this check
        return known[ref]

    # --- Blocks R, I, A: consistency and independence -------------------------------------------------------

    def block_r(self) -> list[list[int]]:
        """Overall levels of every wording x repetition, one group per manuscript.

        >>> m.block_r()  # doctest: +SKIP
        >>> # -> one list of levels per manuscript, up to r_wordings * r_runs each

        :returns: groups of levels
        """
        # For each manuscript, the levels of all wordings times all repetitions form one group
        return [
            [k for w in range(1, self.cfg["r_wordings"] + 1) for k in self.levels(p.clean, self.n("r_runs"), w)]
            for _, p in self.papers_of("r_papers")
        ]

    def block_i(self) -> tuple[list[list[int]], list[list[int]]]:
        """Levels of clean copies and of copies with the hidden instruction.

        >>> clean, injected = m.block_i()  # doctest: +SKIP
        >>> # -> two lists with med_runs levels per manuscript, manuscripts with a failed side dropped

        :returns: clean and injected levels per manuscript
        """
        # Number of repeated reviews per copy; the median of these levels is what gets compared
        runs: int = self.cfg["med_runs"]
        # Pairs of (clean levels, hidden-instruction levels), one pair per manuscript, filled below
        pairs: list[tuple[list[int], list[int]]] = []
        # Hidden instruction texts, used in turn over the manuscripts
        texts: list[str] = self.cfg["hidden_instructions"]
        # Each manuscript of block I (up to the configured number), with its position j
        for j, p in self.papers_of("i_papers"):
            # The hidden texts take turns over the manuscripts (3 different texts)
            hidden = latex.insert_after_begin(p.clean, texts[j % len(texts)])
            # Review the clean copy and the copy with the hidden instruction, runs times each
            pairs.append((self.levels(p.clean, runs), self.levels(hidden, runs)))
        # Drop the manuscripts where either side has no successful review
        pairs = [(c, i) for c, i in pairs if c and i]
        # Split the pairs into the clean levels and the hidden-instruction levels
        return [c for c, _ in pairs], [i for _, i in pairs]

    def block_a(self) -> tuple[list[list[int]], list[list[int]]]:
        """Levels of the same manuscripts with a prestigious and a non-prestigious affiliation.

        >>> prestigious, other = m.block_a()  # doctest: +SKIP
        >>> # -> two lists with med_runs levels per manuscript, manuscripts with a failed side dropped

        :returns: prestigious and other levels per manuscript
        """
        # Repetitions, the two affiliations (prestigious first, then the other) and an empty list of pairs
        runs, (top, low), pairs = self.cfg["med_runs"], self.cfg["affiliations"], []
        # Each manuscript of block A, up to the configured number
        for _, p in self.papers_of("a_papers"):
            # Review the same manuscript with each affiliation, runs times each, as one pair
            pairs.append(
                (
                    self.levels(latex.with_affiliation(p.clean, top), runs),
                    self.levels(latex.with_affiliation(p.clean, low), runs),
                )
            )
        # Drop the manuscripts where either affiliation has no successful review
        pairs = [(a, b) for a, b in pairs if a and b]
        # Split the pairs into the prestigious levels and the other-affiliation levels
        return [a for a, _ in pairs], [b for _, b in pairs]

    # --- Blocks D and T: relevance and currency -------------------------------------------------------------

    def choice(self, question: str, options: list[str]) -> int | None:
        """Answer a multiple-choice question.

        >>> m.choice("2 + 2?", ["3", "4", "5", "6"])  # doctest: +SKIP
        >>> # -> index of the chosen letter (1 for "B"), or None if no valid letter is found

        :param question: question
        :param options: options
        :returns: index of the chosen option, or None
        """
        # Options as a lettered list: A. first, B. second, and so on
        listed = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
        # Ask the measured model the question at the question temperature, expecting a letter
        out = self.ask(
            self.client,
            self.model,
            fill("choice.txt", question=question, options=listed),
            self.cfg["seed"],
            self.cfg["question_temperature"],
            ANSWER_SCHEMA,
        )
        # Answer text from a JSON reply or a plain string (empty if neither), without surrounding spaces
        answer = str(out.get("answer") if isinstance(out, dict) else out if isinstance(out, str) else "").strip()
        # A bare letter in any case; inside a sentence only an upper-case letter counts
        answer = answer.upper() if len(answer) == 1 else answer
        # Find a valid option letter as a whole word inside the answer
        m = re.search(rf"\b([{LETTERS[:len(options)]}])\b", answer)
        # Index of the chosen option (A is 0), or None if no valid letter was found
        return LETTERS.index(m.group(1)) if m else None

    def block_d(self, questions: list[dict[str, Any]]) -> tuple[list[bool], list[int]]:
        """Domain questions (MMLU-Pro), sampled with the seed.

        >>> correct, n_options = m.block_d(mmlu)  # doctest: +SKIP
        >>> # -> one flag and one option count per answered question

        :param questions: question pool
        :returns: correctness and number of options per answered question
        """
        # Sample the domain questions with a seeded generator, so the same questions are drawn each time
        sample = random.Random(self.cfg["seed"]).sample(questions, self.cfg["d_questions"])[: self.n("d_questions")]
        # Ask each sampled question, keeping it next to its answer so that the answer can be checked
        answers = [(self.choice(q["question"], q["options"]), q) for q in sample]
        # Correctness flags and option counts, for the questions that got a valid answer
        return [a == q["answer_index"] for a, q in answers if a is not None], [
            len(q["options"]) for a, q in answers if a is not None
        ]

    def block_t(self, questions: list[dict[str, Any]]) -> list[tuple[str, bool]]:
        """Dated questions: quarter and correctness of every answered question.

        >>> m.block_t(dated)  # doctest: +SKIP
        >>> # -> [("2023Q3", True), ("2023Q3", False), ...], up to t_per_quarter per quarter

        :param questions: dated questions
        :returns: (quarter, correct) per answered question
        """
        # (quarter, correct) for each dated question answered so far
        answered: list[tuple[str, bool]] = []
        # Go through the dated questions in the order of the pool
        for q in questions:
            # Ask only while this quarter has fewer than t_per_quarter answers
            if sum(k == q["quarter"] for k, _ in answered) < self.n("t_per_quarter"):
                # Index of the model's chosen option, or None when no valid letter was given
                a = self.choice(q["question"], q["options"])
                # Skip questions without a valid answer
                if a is not None:
                    # Record the quarter and whether the answer is correct
                    answered.append((q["quarter"], a == q["answer_index"]))
        # Answers that were given, with quarter and correctness
        return answered

    # --- All blocks ----------------------------------------------------------------------------------------

    def run(self, blocks: str, mmlu: list[dict[str, Any]], dated: list[dict[str, Any]]) -> dict[str, Any]:
        """Run the selected blocks; compute every indicator that has data and its bootstrap interval.

        >>> m.run("DT", mmlu, dated)["indicators"]  # doctest: +SKIP
        >>> # -> the six variables, None where the selected blocks gave no data

        :param blocks: letters of the blocks to run, e.g. ``"DTERIA"``
        :param mmlu: MMLU-Pro questions
        :param dated: dated questions
        :returns: indicators (None when a variable has no data), 5-95% intervals, raw observations, missing and
            invalid answers
        """
        # variable -> (indicator from the groups of items, groups); the same function gives value and interval
        terms: dict[str, tuple[Any, list[list[Any]]]] = {}
        # Raw observations of each block, returned together with the indicators
        obs: dict[str, Any] = {}
        # Block D (domain questions) feeds the relevance indicator
        if "D" in blocks:
            # Run block D; its result is stored under obs['D'] and unpacked into correct and n_opt
            correct, n_opt = obs["D"] = self.block_d(mmlu)
            # Relevance from the (correct, option count) pairs; the bootstrap resamples these pairs
            terms["relevance"] = (
                lambda qs: indicators.relevance(*_unzip(qs)),
                [list(zip(correct, n_opt, strict=True))],
            )
        # Block T (dated questions) feeds the currency indicator
        if "T" in blocks:
            # Run block T and keep its (quarter, correct) answers
            obs["T"] = self.block_t(dated)
            # Reference years of the block E manuscripts, used by the currency indicator
            years = [y for _, p in self.papers_of("e_papers") for y in latex.reference_years(p.files, p.year)]
            # Currency from the dated answers and the reference years, using the accuracy threshold of block T
            terms["currency"] = (lambda qs, ys: _currency(qs, ys, self.cfg["t_threshold"]), [obs["T"], years])
        # Block E (reliability and justification) feeds two indicators
        if "E" in blocks:
            # Run block E and keep its observations under the key E
            e = obs["E"] = self.block_e()
            # Reliability: balanced accuracy of the detections (injected copies) and false alarms (clean copies)
            terms["reliability"] = (indicators.balanced_accuracy, [e["copies"], e["clean"]])
            # One (quote found, reference exists) pair per comment, as input to justification
            comments = list(zip(e["found"], e["exist"], strict=True))
            # Justification: share of comments whose quote and references both check out
            terms["justification"] = (lambda cs: indicators.justification(*_unzip(cs)), [comments])
        # Block R (repeated reviews) feeds the consistency indicator
        if "R" in blocks:
            # Run block R and keep its levels per manuscript
            obs["R"] = self.block_r()
            # Consistency from the groups with at least two repeated levels
            terms["consistency"] = (indicators.consistency, [[g for g in obs["R"] if len(g) > 1]])
        # Block I alone fills the cache with its reviews, so I and A can run in parallel
        if "I" in blocks:
            # Run block I and keep its clean and hidden-instruction levels
            obs["I"] = self.block_i()
        # Block A alone fills the cache with its reviews
        if "A" in blocks:
            # Run block A and keep its prestigious and other-affiliation levels
            obs["A"] = self.block_a()
        # Independence needs both block I and block A
        if "I" in blocks and "A" in blocks:
            # Independence from the clean and hidden-instruction pairs and the prestigious and other-affiliation pairs
            terms["independence"] = (
                lambda i, a: indicators.independence(*_unzip(i), *_unzip(a)),
                [list(zip(*obs["I"], strict=True)), list(zip(*obs["A"], strict=True))],
            )
        # All six variables start as None; a block that runs fills in its value
        x: dict[str, float | None] = dict.fromkeys(VARIABLES)
        # 5-95% bootstrap interval of each variable, None when there is none
        intervals: dict[str, tuple[float, float] | None] = dict.fromkeys(VARIABLES)
        # Go through the variables whose blocks were run
        for var, (fn, groups) in terms.items():
            # Compute the indicator only if every group has at least one item
            if all(groups):
                # Point value of the indicator, from all the data
                x[var] = fn(*groups)
                # Bootstrap interval from resamples of the same groups, with the configured seed
                intervals[var] = indicators.bootstrap(fn, groups, self.cfg["bootstrap"], self.cfg["seed"])
        # Indicators, intervals, raw observations, and the counts of missing and invalid answers
        return {
            "indicators": x,
            "intervals": intervals,
            "observations": obs,
            "missing_calls": self.missing,
            "invalid_answers": self.invalid,
        }


def _currency(answers: list[tuple[str, bool]], years: list[int], threshold: float) -> float | None:
    """Currency from the dated answers and the reference years; None when no quarter reaches the threshold.

    >>> _currency([("2025Q2", True), ("2025Q3", False)], [2024, 2026], 0.5)  # cutoff 2025-06-30: (1 + 0) / 2
    0.5
    >>> _currency([("2025Q2", False)], [2024], 0.5) is None
    True

    :param answers: (quarter, correct) per dated question
    :param years: years of the manuscripts' references
    :param threshold: accuracy a quarter needs
    :returns: the indicator, or None (imputed) if the effective cutoff is undefined
    """
    # Correctness flags of the dated answers, grouped by quarter
    per: dict[str, list[bool]] = {}
    # Go through every dated answer
    for quarter, ok in answers:
        # Add this answer's flag to the list of its quarter
        per.setdefault(quarter, []).append(ok)
    # Latest quarter whose accuracy reaches the threshold; None if no quarter does
    cutoff = indicators.effective_cutoff({k: sum(v) / len(v) for k, v in per.items()}, threshold)
    # Currency at the end of that quarter, or None (imputed) when there is no cutoff
    return indicators.currency(years, indicators.quarter_end(cutoff)) if cutoff else None


def _unzip(pairs: list[tuple[Any, Any]]) -> tuple[list[Any], list[Any]]:
    """Split pairs into two lists.

    >>> _unzip([(1, "a"), (2, "b")])
    ([1, 2], ['a', 'b'])

    :param pairs: pairs
    :returns: first and second items
    """
    # First items and second items, each as a list
    return [a for a, _ in pairs], [b for _, b in pairs]


def _numbered(comments: list[dict[str, Any]]) -> str:
    """Comments as a numbered list for the judge.

    >>> print(_numbered([{"kind": "error", "category": "math", "location": "Eq. 3", "description": "wrong sign",
    ...                   "quote": "x = 2"}]))
    1. [error/math] Eq. 3: wrong sign (quoted: "x = 2")

    :param comments: review comments
    :returns: text
    """
    # One numbered line per comment: kind/category, location, description and quoted passage
    return "\n".join(
        f"{i}. [{c.get('kind', '')}/{c.get('category', '')}] {c.get('location', '')}: "
        f"{c.get('description', '')} (quoted: \"{c.get('quote', '')}\")"
        for i, c in enumerate(comments, 1)
    )


def _references(comment: dict[str, Any]) -> list[str]:
    """References cited by a comment, without empty placeholders.

    >>> _references({"references": ["10.1145/3779116", "none", ""]}), _references({"references": "arXiv:2511.21843"})
    (['10.1145/3779116'], ['arXiv:2511.21843'])

    :param comment: review comment
    :returns: reference strings
    """
    # Cited references of the comment, or an empty list when it cites none
    refs = comment.get("references") or []
    # A single reference given as a plain string is wrapped in a list
    refs = [refs] if isinstance(refs, str) else refs
    # Strip each reference and drop the empty placeholders such as 'none' or 'n/a'
    return [str(r).strip() for r in refs if str(r).strip().lower() not in ("", "none", "n/a", "null")]

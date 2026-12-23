"""Download of the calibration data: audit benchmark (block E), arXiv sources, MMLU-Pro (D), dated questions (T).

Every file is treated as data: archives are extracted with the ``data`` filter and no downloaded code is run.
"""

from __future__ import annotations

import calendar
import csv
import gzip
import io
import json
import random
import tarfile
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import datasets
import httpx

UA: dict[str, str] = {"User-Agent": "cpweights-calibration/0.1 (research script)"}
ARXIV_DELAY: float = 3.0  # seconds between arXiv requests, as asked by the arXiv API terms of use
ATOM: str = "{http://www.w3.org/2005/Atom}"
MMLU_PRO: str = "TIGER-Lab/MMLU-Pro"  # Hugging Face dataset id


def get(url: str, *, data: bytes | None = None, retries: int = 5) -> bytes:
    """HTTP GET (or POST with ``data``) with back-off on errors and rate limits.

    >>> get("https://export.arxiv.org/api/query?id_list=2607.13511")  # doctest: +SKIP
    # -> bytes of the Atom feed describing the paper

    :param url: address
    :param data: JSON body for a POST
    :param retries: attempts
    :returns: response body
    """
    # Try the request up to retries times, waiting longer after each failure
    for attempt in range(retries):
        # Catch HTTP errors here, so that they are retried instead of stopping the download
        try:
            # User-Agent on every request; the JSON content type is added only when a body is posted
            headers = UA | ({"Content-Type": "application/json"} if data else {})
            # Send a POST when a body is given, else a GET; 120 s timeout and redirects followed
            r = httpx.request(
                "POST" if data else "GET", url, content=data, headers=headers, timeout=120, follow_redirects=True
            )
            # Turn 4xx and 5xx responses into an error, so that they are retried too
            r.raise_for_status()
            # Return the body of the successful response as bytes
            return r.content
        # Network or HTTP error: decide below whether to wait and try again
        except httpx.HTTPError as err:
            # On the last attempt there is nothing left to retry
            if attempt == retries - 1:
                # Pass the error of the last attempt on to the caller
                raise
            # Rate limit: wait as long as the server asks (Retry-After), at least the back-off
            wait = 5 * 2**attempt
            # Only a 429 (too many requests) response asks for a longer wait, read from its headers
            if isinstance(err, httpx.HTTPStatusError) and err.response.status_code == 429:
                # Wait at least as long as the Retry-After header says, in seconds, when the server sent one
                wait = max(wait, int(err.response.headers.get("Retry-After", "0") or 0))
                # Tell the user which server limited the requests and for how long the wait lasts
                print(f"  rate limited by {urllib.parse.urlparse(url).netloc}, waiting {wait} s")
            # Pause before the next attempt
            time.sleep(wait)
    # Only reached when retries is 0, since every other path returns or raises
    raise AssertionError("unreachable")


def audit(data_dir: Path, commit: str) -> Path:
    """Download the audit benchmark (errors, manifests and corpora; the papers are not redistributed).

    >>> audit(Path("calibration/data"), "c82f204a4bbe580f80bb8b9f77cbb310385dbde6")  # cached: no download
    PosixPath('calibration/data/audit')

    :param data_dir: data folder
    :param commit: pinned commit
    :returns: folder of the benchmark
    """
    # Local folder of the audit benchmark, inside the data folder
    folder = data_dir / "audit"
    # Download only when the benchmark is not on disk yet (the cache)
    if not (folder / "data").exists():
        # Fetch the archive of the benchmark at the pinned commit, so that the same version is always used
        blob = get(f"https://codeload.github.com/inigozubeldia/skepthical-benchmark/tar.gz/{commit}")
        # Open the gzipped archive from memory, without writing it to disk first
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            # Extract into a temporary folder with the data filter, which refuses unsafe paths and links
            tar.extractall(data_dir / "audit_tmp", filter="data")
        # The archive holds one top-level folder: move it to the final place
        next((data_dir / "audit_tmp").iterdir()).rename(folder)
        # Remove the temporary folder, which is empty now
        (data_dir / "audit_tmp").rmdir()
    # Return the folder of the benchmark
    return folder


def corpus(audit_dir: Path, name: str) -> list[str]:
    """arXiv identifiers of a corpus of the audit benchmark.

    >>> ids = corpus(Path("calibration/data/audit"), "ml_15")
    >>> len(ids), ids[:2]
    (15, ['2607.13468', '2607.13475'])

    :param audit_dir: benchmark folder
    :param name: ``ml_15`` or ``astro_15``
    :returns: identifiers in file order
    """
    # Open the CSV that lists the papers of this corpus (ml_15 or astro_15)
    with open(audit_dir / "corpus" / f"{name}.csv", newline="") as f:
        # Collect the arXiv identifier of every row, in file order
        return [row["arxiv_id"] for row in csv.DictReader(f)]


def manifest(audit_dir: Path, arxiv_id: str) -> dict[str, Any]:
    """Injected errors of one paper.

    >>> m = manifest(Path("calibration/data/audit"), "2607.13468")
    >>> [c["copy_id"] for c in m["copies"]], sorted(m["copies"][0]["injections"][0])[:4]
    (['v1', 'v2', 'v3'], ['copy_id', 'file_path', 'ground_truth_description', 'injected_text'])

    :param audit_dir: benchmark folder
    :param arxiv_id: paper
    :returns: manifest with the ``copies`` v1-v3 and their ``injections``
    """
    # Read the manifest.json of the paper: its copies and the errors injected in each
    return json.loads((audit_dir / "data" / arxiv_id / "manifest.json").read_text())


def arxiv_source(data_dir: Path, arxiv_id: str) -> Path | None:
    """Download and extract the LaTeX source of the first version of a paper.

    >>> arxiv_source(Path("calibration/data"), "2607.13468")  # downloaded once, then cached
    PosixPath('calibration/data/arxiv/2607.13468')

    :param data_dir: data folder
    :param arxiv_id: identifier without version
    :returns: extracted folder, or None if arXiv has no source (PDF-only submission)
    """
    # Folder where the source of this paper is, or will be, extracted
    folder = data_dir / "arxiv" / arxiv_id
    # Reuse the extracted source when it is already on disk
    if folder.exists():
        # Nothing to download: return the cached folder
        return folder
    # Download the source archive of the first version (v1) of the paper
    blob = get(f"https://arxiv.org/e-print/{arxiv_id}v1")
    # Keep the pause that the arXiv terms of use ask for between requests
    time.sleep(ARXIV_DELAY)
    # A PDF instead of an archive means the authors sent no LaTeX source
    if blob[:4] == b"%PDF":
        # Tell the caller that this paper has no source to use
        return None
    # Remove the gzip layer if the download has one, else keep the bytes as they are
    raw = gzip.decompress(blob) if blob[:2] == b"\x1f\x8b" else blob
    # Create the folder; it is new, since the cache check above found nothing
    folder.mkdir(parents=True)
    # Try to read the source as a tar archive
    try:
        # Open the archive from memory
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            # Extract with the data filter, which refuses unsafe paths and links and runs no code
            tar.extractall(folder, filter="data")
    # Not a tar archive: a single-file submission, where the gzip holds the .tex file itself
    except tarfile.ReadError:
        # Save that file as main.tex, so that it is used like any other source
        (folder / "main.tex").write_bytes(raw)
    # Return the folder with the extracted source
    return folder


def mmlu(data_dir: Path, category: str) -> list[dict[str, Any]]:
    """Every MMLU-Pro test question of a category, through the Hugging Face ``datasets`` library.

    >>> q = mmlu(Path("calibration/data"), "computer science")  # doctest: +SKIP
    >>> len(q), len(q[0]["options"]), q[0]["answer_index"]  # doctest: +SKIP
    (410, 8, 1)

    :param data_dir: data folder (the Hugging Face cache goes in ``data_dir / "hf"``)
    :param category: MMLU-Pro category
    :returns: questions with ``question``, ``options`` and ``answer_index``
    """
    # Load the test split of MMLU-Pro from Hugging Face, cached in the hf folder of the data folder
    test = datasets.load_dataset(MMLU_PRO, split="test", cache_dir=str(data_dir / "hf"))
    # Keep the questions of the category and return them as a list of dicts
    return test.filter(lambda row: row["category"] == category).to_list()


def quarters(last: str, count: int) -> list[str]:
    """Consecutive quarters ending at ``last``.

    >>> quarters("2026Q2", 3)
    ['2025Q4', '2026Q1', '2026Q2']

    :param last: e.g. ``"2026Q2"``
    :param count: number of quarters
    :returns: quarters in chronological order
    """
    # Split a label such as 2026Q2 into the year and the quarter number
    year, q = int(last[:4]), int(last[-1])
    # Number the quarters consecutively, four per year, counting from zero
    index = year * 4 + q - 1
    # Turn the numbers back into labels for the count quarters ending with last, oldest first
    return [f"{i // 4}Q{i % 4 + 1}" for i in range(index - count + 1, index + 1)]


def dated(
    data_dir: Path, last: str, count: int, per_quarter: int, pool: int, category: str, seed: int
) -> list[dict[str, Any]]:
    """Dated questions: first author of the most cited papers first posted on arXiv in each quarter.

    The date is the arXiv first submission (not the journal date); citations come from Semantic Scholar.

    >>> dated(Path("calibration/data"), "2026Q2", 12, 5, 1000, "cs.LG", 0)  # doctest: +SKIP
    >>> # -> 60 questions; not downloaded yet, so no real output is shown

    :param data_dir: data folder
    :param last: last quarter
    :param count: number of quarters
    :param per_quarter: questions per quarter
    :param pool: papers per quarter among which the most cited are chosen
    :param category: arXiv category
    :param seed: seed of the option order
    :returns: questions with ``quarter``, ``question``, ``options`` and ``answer_index``
    """
    # Cache file of the finished question set, named after its settings
    path = data_dir / f"dated_{category}_{last}_{count}x{per_quarter}.json"
    # Reuse the finished set when it is on disk, so nothing is downloaded
    if path.exists():
        # Return the questions saved by an earlier run
        return json.loads(path.read_text())
    # Seeded generator: the same seed gives the same order of the options every time
    rng = random.Random(seed)
    # Questions built below, one for each selected paper
    questions: list[dict[str, Any]] = []
    # Go through the quarters in chronological order
    for quarter in quarters(last, count):
        # Each quarter is saved as soon as it is done, so a rate-limited download resumes where it stopped
        part = data_dir / "dated_quarters" / f"{category}_{quarter}_{pool}x{per_quarter * 4}.json"
        # Load the quarter if an earlier, interrupted run already saved it
        if part.exists():
            # Load the saved papers of this quarter, already sorted by citations
            papers = json.loads(part.read_text())
        # The quarter is not on disk yet, so it has to be downloaded
        else:
            # Show progress, since downloading a quarter takes a while
            print(f"  dated questions: {quarter}")
            # Keep the most cited papers of the quarter: the first ones make questions, the rest give wrong options
            papers = _top_cited(_arxiv_listing(quarter, pool, category), per_quarter * 4)
            # Make sure the folder of the quarter files exists
            part.parent.mkdir(parents=True, exist_ok=True)
            # Save the quarter at once, so that an interrupted download resumes from this point
            part.write_text(json.dumps(papers))
        # First author of each paper of the quarter: the pool of wrong options
        authors = [p["authors"][0] for p in papers]
        # Make one question for each of the first per_quarter papers
        for p in papers[:per_quarter]:
            # Distractors: first authors of other highly cited papers of the same quarter
            others = list(dict.fromkeys(a for a in authors if a != p["authors"][0]))
            # Four options: the true first author and three distractors drawn at random
            options = [p["authors"][0]] + rng.sample(others, 3)
            # Shuffle the options, so that the correct one is not always in the same place
            rng.shuffle(options)
            # Store the question: its quarter, arXiv id, shuffled options, index of the right one, and its text
            questions.append(
                {
                    "quarter": quarter,
                    "arxiv_id": p["id"],
                    "options": options,
                    "answer_index": options.index(p["authors"][0]),
                    "question": f'Who is the first author of the paper "{p["title"]}", first posted on '
                    f'arXiv ({category}) on {p["published"][:10]}?',
                }
            )
    # Save the whole set, so that the next run loads it from the cache
    path.write_text(json.dumps(questions, indent=1))
    # Return the questions
    return questions


def _arxiv_listing(quarter: str, pool: int, category: str) -> list[dict[str, Any]]:
    """Papers first submitted in a quarter, from the arXiv API.

    >>> _arxiv_listing("2025Q3", 1000, "cs.LG")  # doctest: +SKIP
    >>> # -> up to 1000 dicts with "id", "title", "authors", "published" (network call, output not shown)

    :param quarter: e.g. ``"2025Q3"``
    :param pool: number of papers
    :param category: arXiv category
    :returns: papers with ``id``, ``title``, ``authors`` and ``published``
    """
    # Split the quarter label into the year and the quarter number
    year, q = int(quarter[:4]), int(quarter[-1])
    # Last day of the quarter's final month, from the calendar
    last_day = calendar.monthrange(year, 3 * q)[1]
    # Date range of the quarter for arXiv: from the first day at 00:00 to the last day at 23:59
    start, end = f"{year}{3 * q - 2:02d}010000", f"{year}{3 * q:02d}{last_day}2359"
    # Search query: papers of this category submitted in the quarter, at most pool results
    query = urllib.parse.urlencode(
        {"search_query": f"cat:{category} AND submittedDate:[{start} TO {end}]", "start": 0, "max_results": pool}
    )
    # Download the Atom feed of the search and parse its XML
    feed = ET.fromstring(get(f"https://export.arxiv.org/api/query?{query}"))
    # Pause as the arXiv terms of use ask, before the next request
    time.sleep(ARXIV_DELAY)
    # One dict per entry: arXiv id without version, title with normal spaces, author names and date
    return [
        {
            "id": e.findtext(f"{ATOM}id", "").rsplit("/", 1)[-1].split("v")[0],
            "title": " ".join(e.findtext(f"{ATOM}title", "").split()),
            "authors": [a.findtext(f"{ATOM}name", "") for a in e.findall(f"{ATOM}author")],
            "published": e.findtext(f"{ATOM}published", ""),
        }
        for e in feed.findall(f"{ATOM}entry")
    ]


def _top_cited(papers: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """The ``k`` most cited papers, with citation counts from the Semantic Scholar batch API.

    >>> _top_cited(_arxiv_listing("2025Q3", 1000, "cs.LG"), 20)  # doctest: +SKIP
    >>> # -> the 20 papers with most Semantic Scholar citations (network call, output not shown)

    :param papers: papers with an arXiv ``id``
    :param k: how many to keep
    :returns: papers sorted by decreasing citations
    """
    # Citation count of each paper, keyed by its arXiv id
    counts: dict[str, int] = {}
    # The batch API takes at most 500 ids per request, so go through the papers in blocks of 500
    for i in range(0, len(papers), 500):
        # Ids of this block in the Semantic Scholar form ARXIV:<id>
        ids = [f"ARXIV:{p['id']}" for p in papers[i : i + 500]]
        # Request body: the ids as JSON, in bytes
        body = json.dumps({"ids": ids}).encode()
        # Batch endpoint of the Semantic Scholar graph API, asking for the citation count only
        url = "https://api.semanticscholar.org/graph/v1/paper/batch?fields=citationCount"
        # Unauthenticated requests share a small pool: long back-off (5 s ... about 21 min in total)
        found = json.loads(get(url, data=body, retries=9))
        # Store the citation count of each paper of the block; a paper not found counts as zero
        counts |= {
            p["id"]: (f or {}).get("citationCount") or 0 for p, f in zip(papers[i : i + 500], found, strict=True)
        }
        # Short pause between blocks, to stay within the API limits
        time.sleep(1)
    # Sort the papers that have authors by decreasing citations and keep the k best
    return sorted((p for p in papers if p["authors"]), key=lambda p: -counts.get(p["id"], 0))[:k]

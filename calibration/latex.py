"""LaTeX sources of the calibration manuscripts: flattening, injected errors, edited copies, reference years."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SOURCE_SUFFIXES: tuple[str, ...] = (".tex", ".bbl", ".bib")
AUTHOR_COMMANDS: tuple[str, ...] = (
    "author",
    "affiliation",
    "affil",
    "institute",
    "address",
    "email",
    "thanks",
    "icmlauthor",
    "icmlaffiliation",
    "icmlcorrespondingauthor",
    "IEEEauthorblockN",
    "IEEEauthorblockA",
)
# Spaces (at most one line break) before the next ``[..]`` or ``{..}`` argument of a command;
# the whitespace after the last argument is kept.
_NEXT_ARG: re.Pattern[str] = re.compile(r"[ \t]*\n?[ \t]*(?=[\[{])")  # a blank line ends the arguments
YEAR: re.Pattern[str] = re.compile(r"(?<!\d)(?<!\d\.)(19[5-9]\d|20[0-4]\d)(?!\d)(?!\.\d)")  # not inside arXiv ids


def read_source(folder: Path) -> dict[str, str]:
    """Read every text file of an arXiv source.

    >>> sorted(read_source(Path("calibration/data/arxiv/2607.13511")))
    ['main.tex', 'main1.tex']

    :param folder: extracted source
    :returns: relative path -> content
    """
    # Map the relative path of each source file (forward slashes) to its text; bad bytes become replacement characters
    return {
        p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8", errors="replace")
        for p in sorted(folder.rglob("*"))
        if p.suffix in SOURCE_SUFFIXES and p.is_file()
    }


def toplevel(folder: Path, files: dict[str, str]) -> str:
    r"""Main file: the one declared by arXiv in ``00README.json``, else the largest file with ``\documentclass``.

    >>> folder = Path("calibration/data/arxiv/2607.13511")
    >>> toplevel(folder, read_source(folder))
    'main1.tex'
    >>> toplevel(Path("."), {"a.tex": "\\documentclass{article} long", "b.tex": "\\documentclass{x}"})
    'a.tex'

    :param folder: extracted source
    :param files: its text files
    :returns: relative path of the main file
    """
    # The README that arXiv may add, where the authors declare which file is the main one
    readme = folder / "00README.json"
    # Use the declaration only when the README exists
    if readme.exists():
        # Go through the source files listed in the README
        for src in json.loads(readme.read_text()).get("sources", []):
            # The entry marked as toplevel that is also one of our files is the main file
            if src.get("usage") == "toplevel" and src.get("filename") in files:
                # Return the main file declared by the authors
                return src["filename"]
    # Without a usable README, the candidates are the .tex files with a documentclass line
    mains = [f for f, t in files.items() if f.endswith(".tex") and re.search(r"^\s*\\documentclass", t, re.M)]
    # Of the candidates, the longest file is the paper itself, not a short include
    return max(mains, key=lambda f: len(files[f]))


def inject(files: dict[str, str], injections: list[dict[str, Any]]) -> tuple[dict[str, str], int]:
    """Replace the original passage of every injected error with the modified one.

    >>> inject({"a.tex": "x = 1"}, [{"file_path": "a.tex", "original_text": "1", "injected_text": "2"},
    ...                             {"file_path": "a.tex", "original_text": "9", "injected_text": "0"}])
    ({'a.tex': 'x = 2'}, 1)

    :param files: source files
    :param injections: entries with ``file_path``, ``original_text`` and ``injected_text``
    :returns: modified files and number of injections applied
    """
    # Work on a copy, so that the caller's files stay unchanged; count the injections applied
    out, applied = dict(files), 0
    # Apply the injected errors in order
    for inj in injections:
        # Current text of the file the error belongs to; empty when the file is missing
        text = out.get(inj["file_path"], "")
        # Change the text only where the original passage is still present
        if inj["original_text"] in text:
            # Replace the first occurrence only, so that exactly the passage named in the manifest is changed
            out[inj["file_path"]] = text.replace(inj["original_text"], inj["injected_text"], 1)
            # Count this injection as applied
            applied += 1
    # Return the edited files and how many errors were applied
    return out, applied


def strip_comments(text: str) -> str:
    r"""Remove LaTeX comments (an unescaped ``%`` to the end of the line).

    >>> strip_comments("50\\% done % todo")
    '50\\% done '

    :param text: LaTeX source
    :returns: the source without comments
    """
    # Delete each percent sign that a backslash does not escape, together with the rest of its line
    return re.sub(r"(?<!\\)%.*", "", text)


def flatten(files: dict[str, str], main: str, depth: int = 0) -> str:
    r"""Inline ``\input`` and ``\include`` recursively and drop comments.

    >>> flatten({"main.tex": "A \\input{sec} % note", "sec.tex": "B"}, "main.tex")
    'A B '

    :param files: source files
    :param main: file to start from
    :param depth: recursion depth (guards against include cycles)
    :returns: one LaTeX document
    """
    # Text of the main file without comments; a missing file gives an empty text
    text = strip_comments(files.get(main, ""))
    # Stop after 10 nested includes: deeper nesting is treated as an include cycle
    if depth > 10:
        # Too deep: return the text without expanding it any further
        return text

    # Nested helper: replace one include match with the content of the file it names
    def resolve(m: re.Match[str]) -> str:
        # File name between the braces, without the spaces around it
        name = m.group(2).strip()
        # LaTeX may leave out the .tex suffix, so try the name as written and with .tex
        for candidate in (name, f"{name}.tex"):
            # Use the first candidate that is one of the source files
            if candidate in files:
                # Inline that file, which may include others, one level deeper
                return flatten(files, candidate, depth + 1)
        # Not one of the sources (for example a package): keep the command unchanged
        return m.group(0)

    # Replace every input and include command in the text with the content of its file
    return re.sub(r"\\(input|include)\s*\{([^}]+)\}", resolve, text)


def remove_command(text: str, command: str) -> str:
    r"""Remove every occurrence of a command with all its brace arguments (balanced braces).

    >>> remove_command("T \\author[1]{Ann {B}} x", "author")
    'T  x'

    :param text: LaTeX source
    :param command: command name without backslash
    :returns: the source without the command
    """
    # Pieces of the text that are kept, joined at the end
    out: list[str] = []
    # Position up to which the text has been copied or dropped
    i = 0
    # Pattern of the command: backslash, name, optional star, no letter after; author does not match authorship
    pattern = re.compile(rf"\\{command}\*?(?![A-Za-z])")
    # Go through the occurrences of the command in the text, in order
    for m in pattern.finditer(text):
        # This occurrence lies inside the arguments of a command that was already removed
        if m.start() < i:
            # Its text was dropped together with that command, so skip it
            continue
        # Keep the text between the previous removal and this command
        out.append(text[i : m.start()])
        # Position just after the command name, where its arguments begin
        j = m.end()
        # Skip optional [..] and every {..} argument that follows
        arg = _NEXT_ARG.match(text, j)
        # Repeat while another argument follows, since a command may have several
        while arg is not None:
            # Move to the opening bracket of that argument
            j = arg.end()
            # Matching closing bracket for the opening one, and a nesting counter starting at zero
            close, level = {"[": "]", "{": "}"}[text[j]], 0
            # Scan forward from the opening bracket, one character at a time
            for k in range(j, len(text)):
                # An opening bracket of the same kind deepens the nesting (the comparison adds 1 when true)
                level += text[k] == text[j]
                # A closing bracket of the same kind leaves one level (subtracts 1 when true)
                level -= text[k] == close
                # Nesting back at zero: the argument is complete
                if level == 0:
                    # Continue right after the closing bracket
                    j = k + 1
                    # Stop scanning this argument
                    break
            # The scan ended without a closing bracket, so the rest of the text is taken as the argument
            else:
                # Drop everything up to the end of the text
                j = len(text)
            # Check whether another argument starts at this position
            arg = _NEXT_ARG.match(text, j)
        # Everything before j is handled, so the next copy starts here
        i = j
    # Join the kept pieces and add the text after the last removed command
    return "".join(out) + text[i:]


def insert_after_begin(text: str, snippet: str) -> str:
    r"""Insert a snippet right after ``\begin{document}`` (or at the start).

    >>> insert_after_begin("\\begin{document}Body", "HI")
    '\\begin{document}\nHI\nBody'

    :param text: LaTeX document
    :param snippet: text to insert
    :returns: the edited document
    """
    # Find the begin-document command, if the text has one
    m = re.search(r"\\begin\{document\}", text)
    # Insert position just after that command, or at the start when it is missing
    at = m.end() if m else 0
    # Put the snippet on its own line at that position and return the edited text
    return f"{text[:at]}\n{snippet}\n{text[at:]}"


def with_affiliation(text: str, affiliation: str) -> str:
    r"""Replace authors and affiliations with one given affiliation.

    >>> print(with_affiliation("\\begin{document}\\author{Ann}Body", "MIT"))
    \begin{document}
    \noindent Authors' affiliation: MIT\par
    Body

    :param text: LaTeX document
    :param affiliation: affiliation to show
    :returns: the edited document
    """
    # Remove every command that carries author or affiliation data, such as author and email
    for command in AUTHOR_COMMANDS:
        # Delete the command with all its arguments; the loop repeats this for each name
        text = remove_command(text, command)
    # Add one common affiliation line after the begin-document command, so every manuscript shows the same
    return insert_after_begin(text, f"\\noindent Authors' affiliation: {affiliation}\\par")


def reference_years(files: dict[str, str], latest: int) -> list[int]:
    r"""Publication year of every reference, from the ``.bbl`` (preferred) or ``.bib`` files.

    >>> bbl = "\\bibitem{a} Smith, 2019. \\bibitem{b} arXiv:2301.01234, 2023. \\bibitem{c} Lee 2030"
    >>> reference_years({"refs.bbl": bbl}, latest=2026)  # arXiv id ignored, 2030 > latest
    [2019, 2023]

    :param files: source files
    :param latest: year of the manuscript; later years are ignored
    :returns: one year per reference with a recognisable year
    """
    # Join all .bbl files, the compiled bibliographies, into one text
    bbl = "\n".join(t for f, t in files.items() if f.endswith(".bbl"))
    # Prefer the compiled bibliography, which holds the formatted entries
    if bbl:
        # Split it at each bibitem command, one piece per reference (the text before the first one is dropped)
        entries = re.split(r"\\bibitem", bbl)[1:]
    # No .bbl file: read the BibTeX sources instead
    else:
        # Split the BibTeX text at each @ that starts a line, one piece per entry
        entries = re.split(r"^\s*@", "\n".join(t for f, t in files.items() if f.endswith(".bib")), flags=re.M)[1:]
        # Look for a year field in each entry, for example year = {2019}, ignoring case
        fields = [re.search(r"\byear\s*=\s*[{\"]?\s*(\d{4})", e, re.I) for e in entries]
        # Keep the year when the field was found, otherwise the whole entry, which is then scanned for years
        entries = [m.group(1) if m else e for e, m in zip(entries, fields, strict=True)]
    # Years found, one per reference
    years: list[int] = []
    # Go through the references
    for entry in entries:
        # Years in the entry that are not later than the manuscript year, since later numbers are not publication years
        found = [int(y) for y in YEAR.findall(entry) if int(y) <= latest]
        # Skip references without a usable year
        if found:
            # ponytail: the latest year in an entry is its publication year in most styles
            years.append(max(found))
    # Return one year per reference that has one
    return years

r"""Write the computed tables as LaTeX files.

``python -m cpweights.tables DIR`` writes ``DIR/<file>.tex`` for every table of ``tables.json``: the ``table``
environment, the header and the body rows printed by :mod:`cpweights.paper`.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from cpweights import paper

#: file, rows (key of :data:`cpweights.paper.TABLES`), column specification, header, optional width
#: (``wide``) and font size (``size``) of every computed table, in the order of the text
SPECS: list[dict[str, Any]] = json.loads((Path(__file__).parent / "tables.json").read_text())


def indent(text: str) -> str:
    r"""Indent LaTeX with one tab per open environment.

    >>> indent("\\begin{a}\nx\n\\end{a}").split("\n")
    ['\\begin{a}', '\tx', '\\end{a}', '']

    :param text: LaTeX source
    :returns: the same source, indented, with a final newline
    """
    # indented lines
    out: list[str] = []
    # number of environments open before the current line
    depth: int = 0
    # one line at a time
    for line in text.splitlines():
        # line without its own indentation
        s: str = line.strip()
        # an end line goes back one level, empty lines stay empty
        out.append("\t" * max(depth - s.startswith("\\end{"), 0) + s if s else "")
        # environments opened minus environments closed on this line
        depth += s.count("\\begin{") - s.count("\\end{")
    # lines joined, with a final newline
    return "\n".join(out) + "\n"


def render(spec: dict[str, Any], body: list[str]) -> str:
    r"""LaTeX source of one table.

    >>> spec = {"name": "labels", "spec": "lc", "header": "A & B \\\\"}
    >>> render(spec, ["x & 1 \\\\"]).split("\n")[1:4]
    ['\\begin{table}[H]', '\t\\centering', '\t\\small']

    :param spec: one entry of :data:`SPECS`
    :param body: body rows, one string per row
    :returns: the indented LaTeX source
    """
    # tabular with its font size, rules, header and rows
    rows: list[str] = [spec.get("size", "\\small"), f"\\begin{{tabular}}{{{spec['spec']}}}", "\\toprule"]
    # header between the top rule and the middle rule
    rows += [spec["header"], "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]
    # a wide table also takes the left margin, a normal one is centred in the text width
    inner: list[str] = (
        ["\\begin{adjustwidth}{-\\extralength}{0cm}", "\\centering", *rows, "\\end{adjustwidth}"]
        if spec.get("wide", False)
        else ["\\centering", *rows]
    )
    # comment with the command of the rows, then the table environment
    head: list[str] = [f"% Rows: python -m cpweights.paper {spec['name']}", "\\begin{table}[H]"]
    # whole source, indented
    return indent("\n".join([*head, *inner, "\\end{table}"]))


def write(out: Path, results: Path = paper.RESULTS) -> list[Path]:
    """Write every table of :data:`SPECS` into a folder.

    :param out: folder of the table files, created if missing
    :param results: folder with the CSV files of ``python -m cpweights ... --out``
    :returns: the written files
    """
    # create the folder if missing
    out.mkdir(parents=True, exist_ok=True)
    # written files
    files: list[Path] = []
    # one table at a time
    for spec in SPECS:
        # function that builds the body rows
        fn: Callable[..., list[str]] = paper.TABLES[spec["name"]]
        # rows from the results folder for tables built from CSV files
        body: list[str] = fn(results) if spec["name"] in paper.FROM_RESULTS else fn()
        # file of the table
        path: Path = out / f"{spec['file']}.tex"
        # write the LaTeX source
        path.write_text(render(spec, body))
        # remember the file
        files.append(path)
    # every written file
    return files


def main(argv: list[str] | None = None) -> None:
    """Write the computed tables into the folder given on the command line.

    :param argv: command-line arguments
    """
    # parser named after this module, with the module docstring as help text
    parser: argparse.ArgumentParser = argparse.ArgumentParser(prog="python -m cpweights.tables", description=__doc__)
    # folder of the table files
    parser.add_argument("out", type=Path, help="folder of the .tex files")
    # optional folder with the CSV files of --out, paper_results by default
    parser.add_argument("--results", type=Path, default=paper.RESULTS, help="folder of `python -m cpweights ... --out`")
    # parse argv, or sys.argv when no list is given
    args: argparse.Namespace = parser.parse_args(argv)
    # write the tables and list them
    print("\n".join(str(p) for p in write(args.out, args.results)))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Turn the per-fragment Mulliken JSONs into the LaTeX of Table S6.

For each system it reads the "mulliken" block of

    json_data_eda/perovskite_<key>.json

the normalized fragment-by-band table the CT job prints over a window around the gap.
This collects the two perovskite subsystems out of it, sums everything else into one
"other subsystems" row, and prints the result as the LaTeX table of the SI:

    1_Li / 1_Na x (PbCl4(2-), PbCl2, other) over VBM-3..VBM | CBM..CBM+3

Each column of the printed table is already normalized across the fragments, so the
three rows of a system add up to 1 band by band.

The bold entries are the bands the main-text figure draws, chosen exactly as
../plot_perovskite_data.py chooses them: for each subsystem the occupied band
nearest the VBM carrying more than `--cutoff` of that band, and the virtual band
nearest the CBM that does. The search runs over the whole printed window, so a band
chosen outside the columns shown is simply not marked. The "other subsystems" row is a
remainder rather than a subsystem, and is never marked.

The output needs \\multirow (and nothing else) in the preamble.

Usage:
    python make_mulliken_table.py [revision_dir] [--data-dir json_data_eda]
                                  [--cutoff 0.15] [--output table_s6.tex]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Chosen the same way as in the figure, where it is MULLIKEN_CUTOFF: a band counts as
# carrying a subsystem once more than this much of it is that subsystem's.
DEFAULT_CUTOFF = 0.15

# The band each column holds, as an offset from the HOMO -- 0 is the HOMO (the VBM) and
# +1 the LUMO (the CBM) -- with the name the table prints over it.
BAND_COLUMNS = (
    (-3, "VBM-3"),
    (-2, "VBM-2"),
    (-1, "VBM-1"),
    (0, "VBM"),
    (1, "CBM"),
    (2, "CBM+1"),
    (3, "CBM+2"),
    (4, "CBM+3"),
)


@dataclass(frozen=True)
class Subsystem:
    """One named row of a system's block: a label and the fragments it is made of.

    `fragments` are 0-based indices into the JSON's `contributions`, in the order the
    fragments were defined in the job. Fragment 0 is PbCl2 and fragment 1 is the
    PbCl4(2-) layer; the rest are the spacer molecules, which the table sums into its
    remainder row rather than naming.
    """

    label: str
    fragments: tuple[int, ...]


SUBSYSTEMS = (
    Subsystem(r"PbCl$_4^{2-}$", (1,)),
    Subsystem(r"PbCl$_2$", (0,)),
)
REMAINDER_LABEL = "other subsystems"


@dataclass(frozen=True)
class TableSystem:
    """One system: the JSON it is read from, and the name the table calls it by."""

    key: str
    label: str


SYSTEMS = (
    TableSystem("Liexpt", r"1\_Li"),
    TableSystem("Naexpt", r"1\_Na"),
)

CAPTION = (
    "Normalized Mulliken population analysis for the perovskite heterostructure "
    "bands. The bold numbers indicate the valence and conduction bands presented in "
    "the main text."
)
LABEL = "tab:mulliken"


def load_contributions(path: Path) -> tuple[list[int], list[list[float]]]:
    """The window's HOMO offsets and the fragment-by-band table in `path`'s "mulliken" block."""

    table = json.loads(path.read_text()).get("mulliken")
    if table is None:
        raise SystemExit(f"ERROR: no Mulliken table in {path}")
    offsets = [int(offset) for offset in table["homo_offsets"]]
    contributions = [[float(value) for value in row] for row in table["contributions"]]
    widths = {len(row) for row in contributions}
    if widths != {len(offsets)}:
        raise ValueError(
            f"{path.name}: rows are {sorted(widths)} long where the window holds "
            f"{len(offsets)} bands"
        )
    return offsets, contributions


def subsystem_rows(contributions: list[list[float]]) -> list[tuple[str, list[float]]]:
    """The labelled rows of one system: each named subsystem, then the remainder.

    A named subsystem is the sum of its fragments, and the remainder is what is left of
    each band once those are taken off, so the rows still add up to 1 band by band.
    """

    named = [index for subsystem in SUBSYSTEMS for index in subsystem.fragments]
    if len(set(named)) != len(named):
        raise ValueError("a fragment is claimed by more than one subsystem")
    if max(named) >= len(contributions):
        raise ValueError(
            f"the subsystems need fragment {max(named) + 1}, but the table has "
            f"{len(contributions)} fragments"
        )

    rows = [
        (
            subsystem.label,
            [sum(values) for values in zip(*(contributions[i] for i in subsystem.fragments))],
        )
        for subsystem in SUBSYSTEMS
    ]
    rest = [index for index in range(len(contributions)) if index not in set(named)]
    rows.append((
        REMAINDER_LABEL,
        [sum(values) for values in zip(*(contributions[i] for i in rest))],
    ))
    return rows


def selected_offsets(row: list[float], offsets: list[int], cutoff: float) -> set[int]:
    """The occupied and virtual bands this subsystem is drawn at, as HOMO offsets.

    One from each side of the gap: the band nearest the gap carrying more than `cutoff`
    of itself, or, where the subsystem clears the cutoff nowhere in the window, the band
    on that side it contributes most to -- which is how the figure picks a band for a
    fragment with no clear one, so that it is still drawn.
    """

    chosen = set()
    for occupied in (True, False):
        side = [
            (offset, value)
            for offset, value in zip(offsets, row)
            if (offset <= 0) == occupied
        ]
        if not side:
            continue
        above = [offset for offset, value in side if value > cutoff]
        # The occupied bands run up to the gap and the virtual ones away from it, so
        # the band nearest the gap is the last over the cutoff on the occupied side and
        # the first on the virtual one.
        if above:
            chosen.add(above[-1] if occupied else above[0])
        else:
            chosen.add(max(side, key=lambda pair: pair[1])[0])
    return chosen


def format_value(value: float, bold: bool, precision: int) -> str:
    text = f"{value:.{precision}f}"
    return rf"\textbf{{{text}}}" if bold else text


def build_table(
    data_dir: Path, cutoff: float, precision: int, standalone: bool
) -> str:
    """The LaTeX of the whole table, as one string."""

    column_offsets = [offset for offset, _ in BAND_COLUMNS]
    n_occupied_columns = sum(1 for offset in column_offsets if offset <= 0)
    # Left to right: the system, the subsystem, the occupied bands, the virtual ones,
    # with the rule between the two sides of the gap.
    column_spec = "ll" + "l" * n_occupied_columns + "|" + "l" * (
        len(column_offsets) - n_occupied_columns
    )

    lines = []
    if standalone:
        lines += [
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{{CAPTION}}}",
            rf"\label{{{LABEL}}}",
        ]
    lines += [
        rf"\begin{{tabular}}{{{column_spec}}}",
        " & ".join(["", "Subsystem"] + [name for _, name in BAND_COLUMNS]) + r" \\",
    ]

    for system in SYSTEMS:
        path = data_dir / f"perovskite_{system.key}.json"
        if not path.is_file():
            raise SystemExit(f"ERROR: no Mulliken table at {path}")
        offsets, contributions = load_contributions(path)

        missing = [offset for offset in column_offsets if offset not in offsets]
        if missing:
            raise SystemExit(
                f"ERROR: {path.name} covers HOMO offsets {offsets[0]} to {offsets[-1]}, "
                f"which leaves out {missing}"
            )
        columns = [offsets.index(offset) for offset in column_offsets]

        lines.append(r"\hline")
        rows = subsystem_rows(contributions)
        for position, (label, row) in enumerate(rows):
            # The remainder is not a subsystem of its own, so no band is ever drawn for
            # it and nothing in its row is marked.
            marked = (
                selected_offsets(row, offsets, cutoff)
                if label != REMAINDER_LABEL
                else set()
            )
            values = [
                format_value(row[column], offset in marked, precision)
                for column, offset in zip(columns, column_offsets)
            ]
            system_cell = (
                rf"\multirow{{{len(rows)}}}{{*}}{{{system.label}}}"
                if position == 0
                else ""
            )
            lines.append(" & ".join([system_cell, label] + values) + r" \\")

    lines.append(r"\end{tabular}")
    if standalone:
        lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "revision_dir",
        nargs="?",
        default=str(HERE),
        help="directory holding json_data_eda (default: this script's)",
    )
    parser.add_argument(
        "--data-dir",
        default="json_data_eda",
        help="where the JSONs are, relative to revision_dir (default: json_data_eda)",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=DEFAULT_CUTOFF,
        help="band character a subsystem needs for its band to be marked "
        f"(default: {DEFAULT_CUTOFF})",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=2,
        help="decimal places to print (default: 2)",
    )
    parser.add_argument(
        "--body-only",
        action="store_true",
        help="print the tabular on its own, without the table float and caption",
    )
    parser.add_argument(
        "--output",
        help="write to this file instead of standard output",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    revision_dir = Path(args.revision_dir).resolve()
    data_dir = revision_dir / args.data_dir
    if not data_dir.is_dir():
        sys.exit(f"ERROR: no such directory {data_dir}")

    latex = build_table(
        data_dir, args.cutoff, args.precision, standalone=not args.body_only
    )
    if args.output:
        destination = Path(args.output)
        if not destination.is_absolute():
            destination = revision_dir / destination
        destination.write_text(latex)
        print(f"wrote {destination}", file=sys.stderr)
    else:
        sys.stdout.write(latex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

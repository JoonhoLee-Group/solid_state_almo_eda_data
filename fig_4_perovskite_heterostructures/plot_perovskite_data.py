#!/usr/bin/env python3
"""Plot the perovskite band-energy decomposition figure.

The gap panel marks a negative contribution the way figure 3 does: one full-width bar
per structure, hanging below zero by the terms that lower the gap, with those terms
redrawn as unfilled hatched boxes over the section they cancel.

By default it reads:

    version_2/json_data_eda/perovskite_Liexpt.json
    version_2/json_data_eda/perovskite_Naexpt.json

The Mulliken table that picks the charge-transfer bands comes from each file's
"mulliken" block. The older layout, version_1/03_data (with mulliken_data/*.npy), can
be passed via --data-root.

It only reads from the data directory. Rendered figures are written to a
separate output directory, which defaults to this script's directory.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.constants import physical_constants

try:
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as patheffects
    from matplotlib.patches import FancyArrowPatch, Patch
    from matplotlib.path import Path as MplPath
    from matplotlib.ticker import MultipleLocator
    from matplotlib.transforms import blended_transform_factory
except ImportError:  # pragma: no cover - exercised only in minimal environments.
    plt = None
    patheffects = None
    FancyArrowPatch = None
    Patch = None
    MplPath = None
    MultipleLocator = None
    blended_transform_factory = None

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = SCRIPT_DIR / "version_2"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR

BOHR_IN_ANGSTROM = physical_constants["Bohr radius"][0] * 1e10
HARTREE_TO_EV = physical_constants["Hartree energy in eV"][0]
MULLIKEN_CUTOFF = 0.15

K_PATH_ENDPOINTS = np.array(
    [
        (0.5, 0.5, 0.5),
        (0.0, 0.0, 0.5),
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.5),
    ],
    dtype=float,
)
K_PATH_LABELS = [r"$D_2$", "$A$", r"$\Gamma$", "$L_2$"]
CHARGE_TRANSFER_VBM_ALLOWED_SEGMENT = (1, 2)  # A -> Gamma, excluding crossings elsewhere.
PERIODIC_IMAGE_OFFSETS = np.array(
    np.meshgrid(
        (-1.0, 0.0, 1.0),
        (-1.0, 0.0, 1.0),
        (-1.0, 0.0, 1.0),
        indexing="ij",
    )
).reshape(3, -1).T

COLORS = {
    "purple": "#662D91",
    "blue": "#00ADDC",
    "red": "#F15A22",
    "orange": "#FDB913",
    "green": "#00A651",
    "gray": "gray",
    # The subsystems term takes the gray figure 3 gives the monolayers, so the two
    # gap panels read the same way.
    "subsystems_gray": "darkgray",
}

HOMO_INDICES_LI = (35, 51, 3, 3, 3, 3, 0, 0, 0, 0, 31, 31, 31, 31)
HOMO_INDICES_NA = (35, 51, 3, 3, 3, 3, 3, 3, 3, 3, 31, 31, 31, 31)
ACTIVE_FRAGMENT_COLORS = (COLORS["purple"], COLORS["orange"]) + (COLORS["gray"],) * 12

GAP_BAR_LABELS = ("1_Li (I)", "1_Li (II)", "1_Na (I)", "1_Na (II)")
SOC_CORRECTIONS = np.array([-0.8805000, -0.8805000, -0.8602000, -0.8619000], dtype=float).reshape(-1, 1)
GAP_COMPONENT_LABELS = ("SOC", "Subsystems", "Frozen", "Polarization", "Charge\nTransfer")
GAP_COMPONENT_COLORS = (
    COLORS["green"],
    COLORS["subsystems_gray"],
    # Frozen takes the purple figure 3 gives it, which is the color figure 2 gives
    # Pauli repulsion, the frozen term's dominant component.
    COLORS["purple"],
    COLORS["red"],
    COLORS["orange"],
)

# y range of the gap panel. It has to hold the bar hanging to the sum of the negative
# terms, the row of labels under it, and the total over the top of the stack.
GAP_YLIM = (-4., 4.75)

# Legend row spacing, in font-size units; smaller frees height for panel (b).
LEGEND_LABEL_SPACING = 0.3

# Overlap of panel (b)'s top over the legend's padded bottom edge, in figure heights.
GAP_PANEL_TOP_OVERLAP = 0.004

# Legend anchor in its own axes, before it is raised to align with the "1_Li" label.
LEGEND_ANCHOR = (1.05, 0.5)

# Bar width, in units of the spacing between bars.
GAP_BAR_WIDTH = 0.75

GAP_NEG_HATCH = "////"
# Final stroke width: drawn at 2x and clipped to the box, since matplotlib centers
# edges on the outline.
GAP_NEG_HATCH_LW = 0.75 * 1.35

# Every number in the figure is set in math mode. A text-mode "-" is a hyphen, which
# is narrower than "+", so a column of signed numbers would not line up; the math minus
# matches the plus.
GAP_LABEL_FMT = "${:+3.2f}$"
GAP_TOTAL_FMT = "${:3.2f}$"
# The gap arrows on the band panels, which carry one decimal rather than two.
BAND_GAP_LABEL_FMT = "${:2.1f}$"
# Clearance between a label set against a panel's right spine and the spine itself, in
# points, so it does not read as touching the frame.
BAND_GAP_LABEL_PAD = 3.0

# A number inside a hatched box is read against the hatch, so it is haloed in the
# term's own color the way figure 2 haloes its percentages: the halo blocks out the
# hatch immediately around the digits, leaving them on solid color, and matches the
# box's own border where it reaches an edge.
GAP_LABEL_HALO_LW = 2.5

# How tall a section has to be, in label heights, to carry its label inside. A label's
# measured extent carries the font's ascent and descent, which these labels have
# neither of, so a section somewhat under one label height still holds the digits.
GAP_INSIDE_LABEL_MIN = 0.70

# Labels that go in the row under their bar rather than the stack over it, as
# {bar index: (term indices,)}. 1_Na (II) is the one bar with two sections too short to
# label inside, and stacking both over it drives the total off the top of the panel;
# the frozen one reads just as well underneath, where that bar has nothing else.
GAP_LABELS_BELOW = {3: (2,)}

# Spacing of the labels stacked over a bar, and of the total above them, in label
# heights, and the gap left under the lowest hatched box before the row of labels
# that did not fit inside one.
GAP_ABOVE_LABEL_STEP = 1.0
GAP_ABOVE_LABEL_PAD = 0.09
GAP_BELOW_LABEL_PAD = 0.05

BAND_MARKERS = ("s", "^") + ("v",) * 4 + ("o",) * 4 + ("x",) * 4
SELECTED_FRAGMENT_LABELS = (r"PbCl$_4^{2-}$", r"PbCl$_2$")
SELECTED_FRAGMENT_HANDLE_ORDER = (1, 0)


@dataclass(frozen=True)
class MaterialSpec:
    """Configuration that differs between the Li and Na calculations."""

    key: str
    panel_label: str
    n_occupied: int
    homo_indices: tuple[int, ...]
    gap_fragment_indices: tuple[int, int]
    band_colors: tuple[str, ...]


@dataclass(frozen=True)
class KPathSelection:
    """The subset of the full k-mesh that lies on the plotted high-symmetry path."""

    indices: np.ndarray
    distances: np.ndarray
    special_distances: np.ndarray


@dataclass(frozen=True)
class MaterialData:
    """Loaded arrays and derived plotting data for one material."""

    spec: MaterialSpec
    kpoints: np.ndarray
    kpath: KPathSelection
    orbitals: dict[str, np.ndarray]
    # None where the Mulliken populations that choose the bands are not there.
    charge_transfer_band_pairs: np.ndarray | None


@dataclass(frozen=True)
class PlotStage:
    """One column of the band-structure panel."""

    orbital_key_template: str
    title: str


MATERIAL_SPECS = (
    MaterialSpec(
        key="Liexpt",
        panel_label="1_Li",
        n_occupied=236,
        homo_indices=HOMO_INDICES_LI,
        gap_fragment_indices=(1, 0),
        band_colors=ACTIVE_FRAGMENT_COLORS,
    ),
    MaterialSpec(
        key="Naexpt",
        panel_label="1_Na",
        n_occupied=248,
        homo_indices=HOMO_INDICES_NA,
        gap_fragment_indices=(1, 0),
        band_colors=ACTIVE_FRAGMENT_COLORS,
    ),
)

PLOT_STAGES = (
    PlotStage("frgm_orbs_{index}", "Subsystems"),
    PlotStage("frz_orbs_{index}", "Frozen"),
    PlotStage("pol_orbs_{index}", "Polarization"),
    PlotStage("ct_orbs", "Charge Transfer"),
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the Li/Na perovskite band-energy decomposition figure."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Directory containing json_data_eda and mulliken_data.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for rendered figure files.",
    )
    parser.add_argument(
        "--output-stem",
        default="figure_4_perovskite_heterostructures",
        help="Filename stem used for each rendered format.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=("png", "pdf"),
        help="Output formats passed to matplotlib savefig.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Raster output DPI.")
    parser.add_argument(
        "--path-tolerance",
        type=float,
        default=2e-3,
        help="Tolerance for matching full-mesh k-points to the plotted path.",
    )
    parser.add_argument(
        "--notex",
        action="store_true",
        help="Disable LaTeX text rendering.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure interactively after saving.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and summarize the data without requiring matplotlib.",
    )
    return parser.parse_args(argv)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def pad_staggered(sequences: Sequence[Sequence[float]], pad_value: float = np.nan) -> np.ndarray:
    """Convert a possibly ragged list of orbital-energy rows into a 2D array."""

    arrays = [np.asarray(row, dtype=float) for row in sequences]
    if not arrays:
        return np.empty((0, 0), dtype=float)

    max_len = max(array.size for array in arrays)
    padded = np.full((len(arrays), max_len), pad_value, dtype=float)
    for row_index, array in enumerate(arrays):
        padded[row_index, : array.size] = array
    return padded


def fragment_index(fragment_key: str) -> int:
    return int(fragment_key.split("_", maxsplit=1)[1])


def iter_fragment_keys(container: dict) -> list[str]:
    keys = [key for key in container if key.startswith("frgmt_")]
    return sorted(keys, key=fragment_index)


def convert_kpoints(
    kpoint_blocks: Sequence[Sequence[Sequence[float]]], lattice: np.ndarray
) -> np.ndarray:
    """Convert the JSON k-point blocks onto the fractional convention used here."""

    return np.array(
        [
            lattice.dot(np.asarray(block[0], dtype=float)) / (BOHR_IN_ANGSTROM * 2.0 * np.pi)
            for block in kpoint_blocks
        ],
        dtype=float,
    )


def extract_orbitals(data: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract k-points and all orbital-energy arrays needed by the plot.

    One file carries every stage of a system. A stage the job had not reached when the
    file was written is simply absent. A missing stage is drawn as a blank panel, and
    the gap term that reads it comes out blank too.

    The figure's k-points are the full system's where it has them, and the fragments'
    otherwise -- every stage is sampled on the same mesh, so the two agree.
    """

    lattice = np.asarray(data["lattice_vectors"], dtype=float)
    orbitals: dict[str, np.ndarray] = {}

    final_calc = data.get("final_calc")
    if final_calc is None:
        first_fragment = iter_fragment_keys(data["fragmo"])[0]
        kpoints = convert_kpoints(data["fragmo"][first_fragment]["kpts"], lattice)
    else:
        kpoints = convert_kpoints(final_calc["kpts"], lattice)
        orbitals["ct_orbs"] = (
            pad_staggered(final_calc["orbital_energies"]) * HARTREE_TO_EV
        )

    fragment_sections = (
        ("frgm_orbs", data["fragmo"]),
        ("pol_orbs", data["scfmi"]),
        ("frz_orbs", data["scfmi"].get("frz") or {}),
    )
    for prefix, section in fragment_sections:
        for key in iter_fragment_keys(section):
            index = fragment_index(key)
            orbitals[f"{prefix}_{index}"] = (
                pad_staggered(section[key]["orbital_energies"]) * HARTREE_TO_EV
            )

    # The full system must be as wide as the fragments combined; anything else is a
    # fragment block, which would show polarized fragment bands in the charge-transfer
    # panel.
    fragment_width = sum(
        orbitals[f"frgm_orbs_{fragment_index(key)}"].shape[1]
        for key in iter_fragment_keys(data["fragmo"])
    )
    if "ct_orbs" in orbitals and orbitals["ct_orbs"].shape[1] != fragment_width:
        print(
            f"  charge-transfer bands are {orbitals['ct_orbs'].shape[1]} wide but the "
            f"fragments come to {fragment_width}: this is a fragment block, not the "
            "full system, so it is left out"
        )
        del orbitals["ct_orbs"]

    return kpoints, orbitals


def wrap_fractional_coordinates(kpoints: np.ndarray, tolerance: float) -> np.ndarray:
    """Map k-points into [0, 1), keeping tiny negative zeros near 0."""

    wrapped = np.mod(kpoints, 1.0)
    near_one = wrapped > 1.0 - 5.0 * tolerance
    wrapped[near_one] -= 1.0
    return wrapped


def point_to_segment_distance(
    points: np.ndarray, start: np.ndarray, end: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return distance to a segment, considering equivalent periodic images."""

    vector = end - start
    denominator = float(np.dot(vector, vector))
    best_distances = np.full(points.shape[0], np.inf, dtype=float)
    best_t = np.zeros(points.shape[0], dtype=float)

    for offset in PERIODIC_IMAGE_OFFSETS:
        image_points = points + offset
        if denominator == 0.0:
            t_raw = np.zeros(points.shape[0], dtype=float)
        else:
            t_raw = ((image_points - start) @ vector) / denominator
        t_clipped = np.clip(t_raw, 0.0, 1.0)
        closest = start + t_clipped[:, None] * vector
        distances = np.linalg.norm(image_points - closest, axis=1)

        better = distances < best_distances
        best_distances[better] = distances[better]
        best_t[better] = t_raw[better]

    return best_distances, best_t


def select_kpath(kpoints: np.ndarray, tolerance: float) -> KPathSelection:
    """Select full-mesh k-points that fall on the fixed high-symmetry path."""

    fractional = wrap_fractional_coordinates(kpoints, tolerance)
    selected_indices: list[int] = []
    selected_distances: list[float] = []
    special_distances = [0.0]
    cumulative_distance = 0.0

    for start, end in zip(K_PATH_ENDPOINTS[:-1], K_PATH_ENDPOINTS[1:]):
        segment_length = float(np.linalg.norm(end - start))
        distances, t_raw = point_to_segment_distance(fractional, start, end)
        on_segment = (distances <= tolerance) & (t_raw >= -tolerance) & (t_raw <= 1.0 + tolerance)

        segment_indices = np.where(on_segment)[0]
        if segment_indices.size == 0:
            raise ValueError(f"No k-points matched path segment {start.tolist()} -> {end.tolist()}")

        order = np.argsort(t_raw[segment_indices])
        for index in segment_indices[order]:
            distance = cumulative_distance + np.clip(t_raw[index], 0.0, 1.0) * segment_length
            if selected_indices and index == selected_indices[-1]:
                continue
            selected_indices.append(int(index))
            selected_distances.append(float(distance))

        cumulative_distance += segment_length
        special_distances.append(cumulative_distance)

    return KPathSelection(
        indices=np.asarray(selected_indices, dtype=int),
        distances=np.asarray(selected_distances, dtype=float),
        special_distances=np.asarray(special_distances, dtype=float),
    )


def normalize_mulliken(populations: np.ndarray) -> np.ndarray:
    """Normalize fragment populations by state before applying the cutoff."""

    absolute = np.abs(populations)
    denominators = absolute.sum(axis=0, keepdims=True)
    return np.divide(absolute, denominators, out=np.zeros_like(absolute), where=denominators > 0.0)


def select_charge_transfer_bands(
    populations: np.ndarray, n_occupied: int, cutoff: float = MULLIKEN_CUTOFF
) -> np.ndarray:
    """Choose one occupied and one virtual CT band for each fragment."""

    normalized = normalize_mulliken(populations)
    occupied = normalized[:, :n_occupied]
    virtual = normalized[:, n_occupied:]

    occupied_mask = occupied > cutoff
    vbm_by_fragment = occupied.shape[1] - 1 - np.argmax(occupied_mask[:, ::-1], axis=1)
    vbm_by_fragment[~occupied_mask.any(axis=1)] = 0

    virtual_mask = virtual > cutoff
    cbm_by_fragment = np.argmax(virtual_mask, axis=1)
    cbm_by_fragment[~virtual_mask.any(axis=1)] = 0
    cbm_by_fragment += n_occupied

    return np.column_stack((vbm_by_fragment, cbm_by_fragment)).astype(int)


def select_charge_transfer_bands_in_window(
    contributions: np.ndarray,
    homo_offsets: np.ndarray,
    n_occupied: int,
    cutoff: float = MULLIKEN_CUTOFF,
) -> np.ndarray:
    """Choose one occupied and one virtual CT band per fragment from the printed window.

    The table the CT job prints is already normalized per band, and covers a window
    around the gap rather than every band, so the search runs over what is in it: for
    each fragment the occupied band nearest the HOMO carrying more than `cutoff` of
    that band, and the virtual band nearest the LUMO that does. Offsets are counted
    from the HOMO, so an absolute index is (n_occupied - 1) + offset.

    A fragment with nothing over the cutoff anywhere in the window has no band near the
    gap worth naming; it takes the one it contributes most to on that side, so it is
    still drawn rather than dropping to the bottom of the stack.
    """

    homo = n_occupied - 1
    is_occupied = homo_offsets <= 0

    pairs = []
    for row in contributions:
        chosen = []
        for side, nearest_last in ((is_occupied, True), (~is_occupied, False)):
            values = np.where(side, row, -np.inf)
            above = np.flatnonzero(values > cutoff)
            if above.size:
                index = int(above[-1] if nearest_last else above[0])
            else:
                index = int(np.argmax(values))
            chosen.append(homo + int(homo_offsets[index]))
        pairs.append(chosen)
    return np.asarray(pairs, dtype=int)


def kpath_segment_indices(kpath: KPathSelection, segment: tuple[int, int]) -> np.ndarray:
    """Return full-mesh indices on one selected high-symmetry path segment."""

    start_index, end_index = segment
    if start_index == end_index:
        raise ValueError("Segment endpoints must be different.")
    if min(segment) < 0 or max(segment) >= kpath.special_distances.size:
        raise ValueError(f"Segment {segment} is outside the configured k-path.")

    start = float(kpath.special_distances[start_index])
    end = float(kpath.special_distances[end_index])
    lower, upper = sorted((start, end))
    margin = 10.0 * np.finfo(float).eps * max(1.0, upper)
    on_segment = (kpath.distances >= lower - margin) & (kpath.distances <= upper + margin)
    indices = kpath.indices[on_segment]
    if indices.size == 0:
        raise ValueError(
            f"No k-points matched k-path segment {K_PATH_LABELS[start_index]} "
            f"-> {K_PATH_LABELS[end_index]}."
        )
    return indices


def vbm_search_indices(material: MaterialData, stage: PlotStage) -> np.ndarray | slice:
    """Choose which k-points are allowed to define the VBM for a stage."""

    if stage.orbital_key_template == "ct_orbs":
        return kpath_segment_indices(material.kpath, CHARGE_TRANSFER_VBM_ALLOWED_SEGMENT)
    return slice(None)


def load_material(spec: MaterialSpec, data_root: Path, path_tolerance: float) -> MaterialData:
    """Read one system from its single JSON file.

    Everything the figure needs is in that one file: the fragment stages, the full
    system, and the Mulliken table that picks the charge-transfer bands. A missing
    stage is drawn as a blank panel rather than stopping the figure. The
    version_1/03_data layout has no Mulliken table in its JSON: every band,
    unnormalized, is in a .npy beside it, used when there is one.
    """

    json_path = data_root / "json_data_eda" / f"perovskite_{spec.key}.json"
    mulliken_path = data_root / "mulliken_data" / f"{spec.key}_mulliken_by_frgm.npy"

    data = load_json(json_path)
    if "final_calc" not in data:
        print(f"{spec.key}: no charge-transfer bands in {json_path.name} yet")
    kpoints, orbitals = extract_orbitals(data)

    band_pairs = None
    table = data.get("mulliken")
    if table is not None:
        # The fragment-by-band table the job prints at the end, over a window around
        # the gap, already normalized.
        contributions = np.asarray(table["contributions"], dtype=float)
        if contributions.shape[0] != len(spec.homo_indices):
            raise ValueError(
                f"{json_path} has a Mulliken table of {contributions.shape[0]} "
                f"fragments, but {spec.key} is configured for "
                f"{len(spec.homo_indices)}."
            )
        band_pairs = select_charge_transfer_bands_in_window(
            contributions,
            np.asarray(table["homo_offsets"], dtype=int),
            spec.n_occupied,
        )
    elif mulliken_path.is_file():
        # The version_1/03_data layout: every band, unnormalized, in a .npy.
        mulliken_populations = np.load(mulliken_path)
        if mulliken_populations.shape[0] != len(spec.homo_indices):
            raise ValueError(
                f"{mulliken_path} has {mulliken_populations.shape[0]} fragments, "
                f"but {spec.key} is configured for {len(spec.homo_indices)}."
            )
        band_pairs = select_charge_transfer_bands(mulliken_populations, spec.n_occupied)
    else:
        print(f"{spec.key}: no Mulliken table in {json_path.name} yet")

    return MaterialData(
        spec=spec,
        kpoints=kpoints,
        kpath=select_kpath(kpoints, path_tolerance),
        orbitals=orbitals,
        charge_transfer_band_pairs=band_pairs,
    )


def require_matplotlib() -> None:
    if plt is None:
        raise SystemExit(
            "Matplotlib is required for rendering. Install matplotlib in the active "
            "Python environment, or run with --dry-run to validate the data only."
        )


def configure_matplotlib(use_tex: bool) -> None:
    require_matplotlib()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.linewidth": 0.8,
            "text.usetex": use_tex,
        }
    )


def set_kpath_axis(ax, special_distances: np.ndarray) -> None:
    """Give a panel the k-path frame: lines at the special points, ticks, limits.

    A panel whose stage has no data to draw still gets this, so a blank one is an empty
    frame on the same axis as the rest rather than a default 0-to-1 box.
    """

    for x_position in special_distances:
        ax.axvline(x_position, color="k", lw=0.25, zorder=0, alpha=0.6)
    ax.set_xticks(special_distances)
    ax.set_xticklabels(K_PATH_LABELS)
    ax.set_xlim(special_distances[0], special_distances[-1])


def plot_band_data(
    ax,
    distances: np.ndarray,
    special_distances: np.ndarray,
    energies: np.ndarray,
    color: str,
    homo_index: int,
    marker: str,
    gap_linewidth: float = 1.0,
    background_linewidth: float = 0.0,
):
    """Plot one fragment's bands along the selected k-path."""

    lumo_index = homo_index + 1
    line_handle = None

    for band_index in range(energies.shape[1]):
        linewidth = background_linewidth
        if band_index in (homo_index, lumo_index):
            linewidth = gap_linewidth
        if linewidth <= 0:
            continue

        linestyle = "--" if band_index >= lumo_index else "-"
        if color == COLORS["gray"]:
            plotted = ax.plot(
                distances,
                energies[:, band_index],
                c=color,
                lw=0.5,
                linestyle=linestyle,
                marker="o",
                markersize=1,
                alpha=0.75,
                zorder=-10,
            )
        else:
            plotted = ax.plot(
                distances,
                energies[:, band_index],
                c=color,
                lw=linewidth,
                linestyle=linestyle,
                marker=marker,
                markersize=2.0 * (linewidth / gap_linewidth),
            )
        if band_index == homo_index:
            line_handle = plotted[0]

    set_kpath_axis(ax, special_distances)
    return line_handle


def orbital_key_for_stage(stage: PlotStage, fragment_index_value: int) -> str:
    if "{index}" in stage.orbital_key_template:
        return stage.orbital_key_template.format(index=fragment_index_value)
    return stage.orbital_key_template


def validate_band_index(energies: np.ndarray, index: int, label: str) -> None:
    if index + 1 >= energies.shape[1]:
        raise ValueError(
            f"{label} needs band {index + 1}, but only {energies.shape[1]} bands exist."
        )


def stage_is_available(material: MaterialData, stage: PlotStage) -> bool:
    """Whether a stage has everything it needs to be drawn.

    A missing stage is drawn as a blank panel, its gap term comes out blank, and the
    rest of the figure is still made.
    """

    if stage.orbital_key_template == "ct_orbs":
        return (
            "ct_orbs" in material.orbitals
            and material.charge_transfer_band_pairs is not None
        )
    return all(
        orbital_key_for_stage(stage, index) in material.orbitals
        for index in range(len(material.spec.homo_indices))
    )


def plot_material_panels(axes: Sequence, material: MaterialData) -> tuple[np.ndarray, list]:
    """Plot all four band panels for a material and return full-BZ gap data."""

    if len(axes) != len(PLOT_STAGES):
        raise ValueError(f"Expected {len(PLOT_STAGES)} axes, got {len(axes)}.")

    gaps: list[float] = []
    line_handles: list = []
    path_indices = material.kpath.indices

    for stage_index, stage in enumerate(PLOT_STAGES):
        if not stage_is_available(material, stage):
            set_kpath_axis(axes[stage_index], material.kpath.special_distances)
            gaps.extend([np.nan] * (2 * len(material.spec.homo_indices)))
            continue

        vbms: list[float] = []
        cbms: list[float] = []
        stage_series: list[tuple[np.ndarray, int]] = []
        stage_vbm_indices = vbm_search_indices(material, stage)

        for fragment_idx, homo_index in enumerate(material.spec.homo_indices):
            key = orbital_key_for_stage(stage, fragment_idx)
            if key not in material.orbitals:
                raise KeyError(f"Missing orbital data for {material.spec.key}: {key}")

            full_bz_energies = material.orbitals[key]
            if stage.orbital_key_template == "ct_orbs":
                band_pair = material.charge_transfer_band_pairs[fragment_idx]
                validate_band_index(full_bz_energies, int(band_pair[1]) - 1, key)
                full_bz_energies = full_bz_energies[:, band_pair]
                plot_homo_index = 0
            else:
                validate_band_index(full_bz_energies, homo_index, key)
                plot_homo_index = homo_index

            vbm_energies = full_bz_energies[stage_vbm_indices, plot_homo_index]
            vbms.append(float(np.nanmax(vbm_energies)))
            cbms.append(float(np.nanmin(full_bz_energies[:, plot_homo_index + 1])))
            stage_series.append((full_bz_energies[path_indices], plot_homo_index))

        reference_vbm = float(np.nanmax(vbms))
        gaps.extend(vbms)
        gaps.extend(cbms)

        for fragment_idx, (energies, plot_homo_index) in enumerate(stage_series):
            handle = plot_band_data(
                axes[stage_index],
                material.kpath.distances,
                material.kpath.special_distances,
                energies - reference_vbm,
                material.spec.band_colors[fragment_idx],
                plot_homo_index,
                BAND_MARKERS[fragment_idx],
            )
            line_handles.append(handle)

    for ax in axes:
        ax.grid(False)

    return np.asarray(gaps, dtype=float), line_handles


def compute_gap_decomposition(
    gaps_by_material: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return direct/indirect gap differences and staged gap contributions."""

    gaps = np.asarray(gaps_by_material, dtype=float)
    n_materials = len(MATERIAL_SPECS)
    n_stages = len(PLOT_STAGES)
    n_fragments = len(MATERIAL_SPECS[0].homo_indices)
    extrema = gaps.reshape(n_materials, n_stages, 2, n_fragments)
    extrema = extrema.transpose(0, 3, 1, 2)

    direct_gaps = []
    indirect_gaps = []
    for material_index, spec in enumerate(MATERIAL_SPECS):
        cbm_fragment, vbm_fragment = spec.gap_fragment_indices
        direct_gaps.append(
            extrema[material_index, cbm_fragment, :, 1]
            - extrema[material_index, cbm_fragment, :, 0]
        )
        indirect_gaps.append(
            extrema[material_index, cbm_fragment, :, 1]
            - extrema[material_index, vbm_fragment, :, 0]
        )

    direct_gaps = np.asarray(direct_gaps, dtype=float)
    indirect_gaps = np.asarray(indirect_gaps, dtype=float)
    direct_minus_indirect = direct_gaps - indirect_gaps

    stacked_gaps = np.vstack((direct_gaps, indirect_gaps))
    ordered_gaps = stacked_gaps[[0, 2, 1, 3], :]
    staged_contributions = np.zeros_like(ordered_gaps)
    staged_contributions[:, 0] = ordered_gaps[:, 0]
    staged_contributions[:, 1:] = np.diff(ordered_gaps, axis=1)

    return direct_minus_indirect, staged_contributions


def clip_stroke_inside(ax, artist, vertices) -> None:
    """Clip an artist to its own outline, so a doubled stroke stays inside it.

    Matplotlib centers an edge on the outline, so half of it lies outside the shape and
    over whatever the shape is drawn on. Clipping to the shape removes that outer half;
    the caller compensates by stroking at twice the intended width.
    """
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(vertices) - 2) + [MplPath.CLOSEPOLY]
    artist.set_clip_path(MplPath(vertices, codes), transform=ax.transData)


def text_descent(fig, text_obj) -> float:
    """How far a text's lowest ink falls below its own baseline, in display units.

    Measured from a copy anchored on its baseline, so it covers whatever the text is
    set in -- plain, mathtext or TeX.
    """

    probe = fig.text(
        0.5,
        0.5,
        text_obj.get_text(),
        fontproperties=text_obj.get_fontproperties(),
        va="baseline",
    )
    bbox = probe.get_window_extent(renderer=fig.canvas.get_renderer())
    probe.remove()
    return float(fig.transFigure.transform((0.5, 0.5))[1] - bbox.y0)


def text_baseline(fig, text_obj) -> float:
    """Display-space y of a text's baseline: the bottom of its box, less its descent."""

    bbox = text_obj.get_window_extent(renderer=fig.canvas.get_renderer())
    return float(bbox.y0 + text_descent(fig, text_obj))


def raise_legend_to_baseline(fig, legend, legend_ax, reference_text) -> float:
    """Shift `legend` so its first entry sits on `reference_text`'s baseline.

    Returns the shift as a fraction of the figure height, positive upwards -- the
    space freed under the legend, which panel (b) is grown into.
    """

    fig.canvas.draw()
    shift = text_baseline(fig, reference_text) - text_baseline(
        fig, legend.get_texts()[0]
    )
    # The anchor moves in figure coordinates: a point anchor carries the whole legend
    # with it, and going through the figure keeps the shift clear of the axes it
    # happens to be hung in.
    anchor_x, anchor_y = legend_ax.transAxes.transform(LEGEND_ANCHOR)
    legend.set_bbox_to_anchor(
        fig.transFigure.inverted().transform((anchor_x, anchor_y + shift)),
        transform=fig.transFigure,
    )
    return shift / fig.bbox.height


def label_height_in_data(ax, sample: str = GAP_LABEL_FMT.format(0.0)) -> float:
    """Height of one bar label in y-data units. The axis limits must already be set."""

    renderer = ax.figure.canvas.get_renderer()
    dummy = ax.text(0.0, 0.0, sample)
    bbox = dummy.get_window_extent(renderer=renderer)
    dummy.remove()
    y0_display = ax.transData.transform((0.0, 0.0))[1]
    y1_display = ax.transData.transform((0.0, 1.0))[1]
    pixels_per_unit = abs(y1_display - y0_display) or 1.0
    return float(bbox.height / pixels_per_unit)


def label_half_width_in_data(ax) -> float:
    """Half the width of a signed bar number, in x-data units.

    Labels are right-aligned at this offset so the digits of signed and unsigned
    numbers line up.
    """

    renderer = ax.figure.canvas.get_renderer()
    probe = ax.text(0.0, 0.0, GAP_LABEL_FMT.format(0.0))
    width = probe.get_window_extent(renderer=renderer).width
    probe.remove()
    inverted = ax.transData.inverted()
    return float(
        inverted.transform((width / 2.0, 0.0))[0] - inverted.transform((0.0, 0.0))[0]
    )


def text_centered_on_ink(ax, x: float, y: float, label: str, **kwargs):
    """Draw `label` with the middle of its digits on `y`.

    Matplotlib centers a label on its font box, which carries an ascent and a descent
    that these digits do not use, so a label centered that way sits high in its section
    and runs into the top edge of a shallow one. Centering the ink itself leaves the
    same clearance above and below, which is all the room a shallow section has to give.
    """

    artist = ax.text(x, y, label, va="baseline", **kwargs)
    if plt.rcParams["text.usetex"]:
        measured, ismath = label, "TeX"
    else:
        ismath = label.startswith("$") and label.endswith("$")
        measured = label[1:-1] if ismath else label
    _, height, descent = ax.figure.canvas.get_renderer().get_text_width_height_descent(
        measured, artist.get_fontproperties(), ismath
    )
    baseline = ax.transData.transform((x, y))[1] - (height - descent) / 2.0
    artist.set_y(float(ax.transData.inverted().transform((0.0, baseline))[1]))
    return artist


def gap_bar_spans(values: np.ndarray) -> tuple[dict[int, tuple[float, float]], float, float]:
    """Where each term of one bar sits: {column: (bottom, top)}, and the bar's ends.

    The terms that lower the gap are stacked first, so the bar hangs from zero down to
    their sum, and the terms that raise it stack up from there; the top of the bar is
    the total. A term that is exactly zero gets no section at all.
    """

    spans: dict[int, tuple[float, float]] = {}

    bottom = 0.0
    for column, value in enumerate(values):
        if value < 0.0:
            spans[column] = (bottom + value, bottom)
            bottom += value
    negative_total = bottom

    for column, value in enumerate(values):
        if value > 0.0:
            spans[column] = (bottom, bottom + value)
            bottom += value

    return spans, negative_total, bottom


def plot_stacked_gap_bars(
    ax, data: np.ndarray, color_cycle: Sequence[str], bar_width: float = GAP_BAR_WIDTH
):
    """Plot signed stacked bars for the gap decomposition panel.

    Each structure gets one bar, built by :func:`gap_bar_spans`. The sub-zero part of a
    bar is redrawn as an unfilled hatched box in the term's own color, over the section
    it cancels, which is how figure 3's gap panel marks what a negative term takes
    away.

    A label goes inside its own section when the section is tall enough to hold it,
    in white -- a hatched box is unfilled, but it lies over the section it cancels, so
    its label is read against that section too. Otherwise it goes in the row under the
    lowest hatched box (a negative term) or in the stack over the bar (a positive one),
    on the background and so in the term's own color. The total sits above both.
    """

    data = np.asarray(data, dtype=float)
    n_rows, _ = data.shape
    x_positions = np.arange(n_rows)
    if not 0.0 < bar_width <= 1.0:
        raise ValueError("bar_width must be in (0, 1].")

    ax.set_xlim(-0.5, n_rows - 0.5)
    text_height = label_height_in_data(ax)
    label_right = label_half_width_in_data(ax)
    min_inside_height = GAP_INSIDE_LABEL_MIN * text_height

    for row_index, values in enumerate(data):
        x_center = float(x_positions[row_index])
        spans, negative_total, bar_top = gap_bar_spans(values)

        # Terms that raise the gap.
        above_labels = []
        below_labels = []
        send_below = GAP_LABELS_BELOW.get(row_index, ())
        for column, value in enumerate(values):
            if column not in spans or value <= 0.0:
                continue
            bottom, top = spans[column]
            ax.bar(
                x_center,
                value,
                bottom=bottom,
                width=bar_width,
                color=color_cycle[column],
                zorder=1,
            )
            # The hatched boxes cover everything below zero, so a label belongs in the
            # part of its section that is still visible there.
            visible_bottom = max(bottom, 0.0)
            if top - visible_bottom >= min_inside_height:
                text_centered_on_ink(
                    ax,
                    x_center + label_right,
                    (visible_bottom + top) / 2.0,
                    GAP_LABEL_FMT.format(value),
                    color="white",
                    ha="right",
                    zorder=5,
                )
            elif column in send_below:
                below_labels.append((value, color_cycle[column]))
            else:
                above_labels.append((value, color_cycle[column]))

        # Terms that lower the gap.
        for column, value in enumerate(values):
            if column not in spans or value >= 0.0:
                continue
            bottom, top = spans[column]
            vertices = [
                (x_center - bar_width / 2.0, bottom),
                (x_center + bar_width / 2.0, bottom),
                (x_center + bar_width / 2.0, top),
                (x_center - bar_width / 2.0, top),
                (x_center - bar_width / 2.0, bottom),
            ]
            patch = ax.bar(
                x_center,
                value,
                bottom=top,
                width=bar_width,
                facecolor="none",
                edgecolor=color_cycle[column],
                hatch=GAP_NEG_HATCH,
                linewidth=2.0 * GAP_NEG_HATCH_LW,
                zorder=2.5,
            ).patches[0]
            clip_stroke_inside(ax, patch, vertices)
            if top - bottom >= min_inside_height:
                text_centered_on_ink(
                    ax,
                    x_center + label_right,
                    (bottom + top) / 2.0,
                    GAP_LABEL_FMT.format(value),
                    color="white",
                    ha="right",
                    zorder=5,
                    path_effects=[
                        patheffects.withStroke(
                            linewidth=GAP_LABEL_HALO_LW,
                            foreground=color_cycle[column],
                        )
                    ],
                )
            else:
                below_labels.append((value, color_cycle[column]))

        # Labels that did not fit inside a section: under the lowest box, and stacked
        # over the top of the bar, with the total above them.
        y_label = negative_total - GAP_BELOW_LABEL_PAD * text_height
        for value, color in below_labels:
            ax.text(
                x_center + label_right,
                y_label,
                GAP_LABEL_FMT.format(value),
                color=color,
                ha="right",
                va="top",
                zorder=5,
            )
            y_label -= GAP_ABOVE_LABEL_STEP * text_height

        y_label = bar_top + GAP_ABOVE_LABEL_PAD * text_height
        for value, color in above_labels:
            ax.text(
                x_center + label_right,
                y_label,
                GAP_LABEL_FMT.format(value),
                color=color,
                ha="right",
                va="bottom",
                zorder=5,
            )
            y_label += GAP_ABOVE_LABEL_STEP * text_height

        ax.text(
            x_center + label_right,
            y_label,
            GAP_TOTAL_FMT.format(bar_top),
            color="k",
            ha="right",
            va="bottom",
            zorder=5,
        )

    ax.axhline(0.0, color="k", zorder=0, lw=0.25)
    ax.set_xticks(x_positions)


def add_gap_label(
    ax,
    energy_start: float,
    energy_end: float,
    energy_reference: float,
    text_offset: float,
    arrow_offset: float,
    text_y_offset: float,
    *,
    text_at_axis_right: bool = False,
) -> None:
    """Draw the gap arrow for one band panel, with its value beside it.

    `text_at_axis_right` puts the value against the right spine instead of beside the
    arrow, for a panel where the bands leave no room next to it. Its baseline sits
    `text_y_offset` above the energy zero; `text_offset` does not apply, since the
    spine itself fixes the horizontal position.
    """

    if not (np.isfinite(energy_start) and np.isfinite(energy_end)):
        return
    arrow = FancyArrowPatch(
        (0.95 + arrow_offset, energy_start - energy_reference),
        (0.95 + arrow_offset, energy_end - energy_reference),
        arrowstyle="|-|",
        mutation_scale=5,
        shrinkA=1,
        shrinkB=1,
        capstyle="butt",
        lw=0.75,
        color=COLORS["red"],
        zorder=100,
        transform=ax.transData,
    )
    arrow.set_clip_on(False)
    ax.add_patch(arrow)
    label = BAND_GAP_LABEL_FMT.format(energy_start - energy_end)
    if text_at_axis_right:
        # x in axes fractions so it sits on the spine whatever the k-path is, y in data
        # so the baseline is placed against the energy scale, then backed off the
        # spine by a fixed number of points rather than a share of the panel's width.
        ax.annotate(
            label,
            xy=(1.0, text_y_offset),
            xycoords=blended_transform_factory(ax.transAxes, ax.transData),
            xytext=(-BAND_GAP_LABEL_PAD, 0.0),
            textcoords="offset points",
            ha="right",
            va="baseline",
            color=COLORS["red"],
        )
        return

    ax.text(
        np.sum(ax.get_xlim()) / 2.0 + text_offset,
        (energy_start + energy_end - 2.0 * energy_reference) / 2.0 + text_y_offset,
        label,
        ha="left",
        va="center",
        color=COLORS["red"],
    )


def render_figure(materials: Sequence[MaterialData], use_tex: bool):
    configure_matplotlib(use_tex)

    fig = plt.figure(figsize=(6.75, 3.0))
    grid = fig.add_gridspec(
        nrows=2,
        ncols=6,
        wspace=0.18,
        hspace=0.25,
        left=0.075,
        right=0.98,
        top=0.875,
        bottom=0.1,
        height_ratios=[1, 1],
        width_ratios=[4.1, 0.35, 1, 1, 1, 1],
    )

    gap_ax = fig.add_subplot(grid[1, 0])
    legend_ax = fig.add_subplot(grid[0, 0])
    top_axes = [fig.add_subplot(grid[0, col]) for col in range(2, 6)]
    bottom_axes = [fig.add_subplot(grid[1, col]) for col in range(2, 6)]

    fig.text(30 / 2025, 797 / 900, "(a)", ha="left", va="bottom")
    gap_panel_label = fig.text(30 / 2025, 408 / 900, "(b)", ha="left", va="bottom")
    top_panel_label = fig.text(
        948 / 2025, 837 / 900, materials[0].spec.panel_label, ha="left", va="bottom"
    )
    fig.text(948 / 2025, 408 / 900, materials[1].spec.panel_label, ha="left", va="bottom")

    legend_ax.axis("off")
    gaps_by_material = []
    band_handles = []
    for axes, material in ((top_axes, materials[0]), (bottom_axes, materials[1])):
        gaps, handles = plot_material_panels(axes, material)
        gaps_by_material.append(gaps)
        band_handles.extend(handles[: len(material.spec.homo_indices)])

    top_axes[0].set_ylabel(r"$E - E_f$ (eV)", labelpad=1)
    bottom_axes[0].set_ylabel(r"$E - E_f$ (eV)", labelpad=1)

    for ax in top_axes:
        ax.set_xticklabels([])

    for ax in top_axes + bottom_axes:
        ax.set_ylim(-4.5, 4.5)
        ax.yaxis.set_major_locator(MultipleLocator(3))
        ax.yaxis.set_minor_locator(MultipleLocator(1))

    for ax in top_axes[1:] + bottom_axes[1:]:
        ax.set_yticklabels([])

    top_panel_labels = (
        (top_axes[0], 0.0, "Subsystems\n(c)"),
        (top_axes[1], 0.0, "Frozen\n(d)"),
        (top_axes[2], 0.0, "Polarization\n(e)"),
        (top_axes[3], 0.25, "Charge\nTransfer"),
        (top_axes[3], 0.0, "  \n(f)"),
    )
    for ax, x_position, label in top_panel_labels:
        ax.text(
            x_position,
            1.275,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            linespacing=1.0,
        )

    for ax, label in zip(bottom_axes, ("(g)", "(h)", "(i)", "(j)")):
        ax.text(0.0, 1.025, label, transform=ax.transAxes, ha="left", va="bottom")

    direct_minus_indirect, staged_contributions = compute_gap_decomposition(gaps_by_material)
    add_gap_label(top_axes[0], 0.0, direct_minus_indirect[0, 0], 0.0, 0.3, 0.0, -0.2)
    add_gap_label(bottom_axes[0], 0.0, direct_minus_indirect[1, 0], 0.0, 0.3, 0.0, -0.2)
    add_gap_label(top_axes[1], 0.0, direct_minus_indirect[0, 1], 0.0, 0.3, 0.0, -0.25)
    add_gap_label(bottom_axes[1], 0.0, direct_minus_indirect[1, 1], 0.0, 0.3, 0.0, 0.0)
    add_gap_label(
        top_axes[2], -direct_minus_indirect[0, 2], 0.0, 0.0, 0.27, 0.0, 0.25,
        text_at_axis_right=True,
    )
    add_gap_label(bottom_axes[2], 0.0, direct_minus_indirect[1, 2], 0.0, 0.3, 0.0, 0.0)
    add_gap_label(
        top_axes[3], -direct_minus_indirect[0, 3], 0.0, 0.0, 0.27, 0.0, 0.25,
        text_at_axis_right=True,
    )
    add_gap_label(bottom_axes[3], 0.0, direct_minus_indirect[1, 3], 0.0, 0.3, 0.0, 0.65)

    selected_band_handles = [band_handles[index] for index in SELECTED_FRAGMENT_HANDLE_ORDER]
    component_handles = [
        Patch(facecolor=color, edgecolor="none", label=label)
        for color, label in zip(GAP_COMPONENT_COLORS, GAP_COMPONENT_LABELS)
    ]
    legend_handles = selected_band_handles + component_handles[1:] + [component_handles[0]]
    legend_labels = (
        list(SELECTED_FRAGMENT_LABELS)
        + list(GAP_COMPONENT_LABELS[1:])
        + [GAP_COMPONENT_LABELS[0]]
    )
    legend = legend_ax.legend(
        legend_handles,
        legend_labels,
        loc="center right",
        ncol=1,
        frameon=False,
        columnspacing=0.35,
        alignment="right",
        handletextpad=0.3,
        labelspacing=LEGEND_LABEL_SPACING,
        bbox_to_anchor=LEGEND_ANCHOR,
    )

    # Panel (b) takes the space the legend gives up: its top goes just under the
    # legend's bottom edge, so tightening the legend's rows makes the panel taller. It
    # is resized before its bars are drawn, since they decide what fits inside a
    # section by measuring a label against the axis, and so need the final scale.
    raise_legend_to_baseline(fig, legend, legend_ax, top_panel_label)
    fig.canvas.draw()
    position = gap_ax.get_position()
    label_offset = gap_panel_label.get_position()[1] - position.y1
    legend_bottom = (
        legend.get_window_extent(renderer=fig.canvas.get_renderer()).y0 / fig.bbox.height
    )
    top = legend_bottom + GAP_PANEL_TOP_OVERLAP
    gap_ax.set_position((position.x0, position.y0, position.width, top - position.y0))
    gap_panel_label.set_y(top + label_offset)

    bar_values = np.concatenate((SOC_CORRECTIONS, staged_contributions), axis=1)
    gap_ax.set_ylim(GAP_YLIM)
    plot_stacked_gap_bars(gap_ax, bar_values, GAP_COMPONENT_COLORS)
    gap_ax.set_ylabel("Band Gap (eV)", labelpad=0)
    gap_ax.set_xticklabels(GAP_BAR_LABELS)
    gap_ax.yaxis.set_major_locator(MultipleLocator(3))
    gap_ax.yaxis.set_minor_locator(MultipleLocator(1))

    return fig, bar_values


def summarize_dry_run(materials: Sequence[MaterialData]) -> None:
    gaps_by_material = []
    for material in materials:
        gaps, _ = compute_gap_data_without_plotting(material)
        gaps_by_material.append(gaps)
        print(
            f"{material.spec.key}: {len(material.kpath.indices)} k-path points "
            f"from {material.kpoints.shape[0]} full-mesh points"
        )
        print(f"  k-path indices: {material.kpath.indices.tolist()}")
        pairs = material.charge_transfer_band_pairs
        print(
            "  CT band pairs for first two fragments: "
            + ("none (no Mulliken populations)" if pairs is None
               else f"{pairs[:2].tolist()}")
        )
        missing = [stage.title for stage in PLOT_STAGES
                   if not stage_is_available(material, stage)]
        if missing:
            print(f"  stages left blank: {', '.join(missing)}")

    _, staged_contributions = compute_gap_decomposition(gaps_by_material)
    bar_values = np.concatenate((SOC_CORRECTIONS, staged_contributions), axis=1)
    print("Gap decomposition rows:", ", ".join(GAP_BAR_LABELS))
    print("Columns:", ", ".join(label.replace("\n", " ") for label in GAP_COMPONENT_LABELS))
    print(np.array2string(bar_values, precision=3, suppress_small=False))


def compute_gap_data_without_plotting(material: MaterialData) -> tuple[np.ndarray, list]:
    """Compute the same full-BZ gap data as plot_material_panels without Matplotlib."""

    gaps: list[float] = []
    for stage in PLOT_STAGES:
        if not stage_is_available(material, stage):
            gaps.extend([np.nan] * (2 * len(material.spec.homo_indices)))
            continue

        vbms: list[float] = []
        cbms: list[float] = []
        stage_vbm_indices = vbm_search_indices(material, stage)
        for fragment_idx, homo_index in enumerate(material.spec.homo_indices):
            key = orbital_key_for_stage(stage, fragment_idx)
            full_bz_energies = material.orbitals[key]
            if stage.orbital_key_template == "ct_orbs":
                band_pair = material.charge_transfer_band_pairs[fragment_idx]
                full_bz_energies = full_bz_energies[:, band_pair]
                plot_homo_index = 0
            else:
                plot_homo_index = homo_index

            vbm_energies = full_bz_energies[stage_vbm_indices, plot_homo_index]
            vbms.append(float(np.nanmax(vbm_energies)))
            cbms.append(float(np.nanmin(full_bz_energies[:, plot_homo_index + 1])))
        gaps.extend(vbms)
        gaps.extend(cbms)
    return np.asarray(gaps, dtype=float), []


def save_figure(
    fig, output_dir: Path, output_stem: str, formats: Sequence[str], dpi: int
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written_paths = []
    for fmt in formats:
        clean_format = fmt.lower().lstrip(".")
        output_path = output_dir / f"{output_stem}.{clean_format}"
        savefig_kwargs = (
            {"dpi": dpi} if clean_format in {"png", "jpg", "jpeg", "tif", "tiff"} else {}
        )
        fig.savefig(output_path, **savefig_kwargs)
        written_paths.append(output_path)
    return written_paths


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    materials = [
        load_material(spec, args.data_root, args.path_tolerance) for spec in MATERIAL_SPECS
    ]

    if args.dry_run:
        summarize_dry_run(materials)
        return 0

    fig, _ = render_figure(materials, not args.notex)
    written_paths = save_figure(fig, args.output_dir, args.output_stem, args.formats, args.dpi)
    for path in written_paths:
        print(f"Wrote {path}")
    if args.show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

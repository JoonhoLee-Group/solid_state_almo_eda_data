#!/usr/bin/env python3
"""Plot the perovskite band-energy decomposition figure.

The script expects the cleaned data layout used in this repository:

    03_data/json_data_eda/perovskite_Liexpt.json
    03_data/json_data_eda/perovskite_Naexpt.json
    03_data/mulliken_data/Liexpt_mulliken_by_frgm.npy
    03_data/mulliken_data/Naexpt_mulliken_by_frgm.npy

It only reads from the data directory. Rendered figures are written to a
separate output directory, which defaults to ``figures``.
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
    from matplotlib.patches import FancyArrowPatch, Patch
    from matplotlib.ticker import MultipleLocator
except ImportError:  # pragma: no cover - exercised only in minimal environments.
    plt = None
    FancyArrowPatch = None
    Patch = None
    MultipleLocator = None

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = SCRIPT_DIR / "03_data"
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
}

HOMO_INDICES_LI = (35, 51, 3, 3, 3, 3, 0, 0, 0, 0, 31, 31, 31, 31)
HOMO_INDICES_NA = (35, 51, 3, 3, 3, 3, 3, 3, 3, 3, 31, 31, 31, 31)
ACTIVE_FRAGMENT_COLORS = (COLORS["purple"], COLORS["orange"]) + (COLORS["gray"],) * 12

GAP_BAR_LABELS = ("1_Li (I)", "1_Li (II)", "1_Na (I)", "1_Na (II)")
SOC_CORRECTIONS = np.array([-0.8805000, -0.8805000, -0.8602000, -0.8619000], dtype=float).reshape(-1, 1)
GAP_COMPONENT_LABELS = ("SOC", "Subsystems", "Frozen", "Polarization", "Charge\nTransfer")
GAP_COMPONENT_COLORS = (
    COLORS["green"],
    COLORS["gray"],
    COLORS["blue"],
    COLORS["red"],
    COLORS["orange"],
)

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
    charge_transfer_band_pairs: np.ndarray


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


def extract_orbitals(raw_data: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract k-points and all orbital-energy arrays needed by the plot."""

    lattice = np.asarray(raw_data["lattice_vectors"], dtype=float)
    kpoints = convert_kpoints(raw_data["final_calc"]["kpts"], lattice)

    orbitals: dict[str, np.ndarray] = {
        "ct_orbs": pad_staggered(raw_data["final_calc"]["orbital_energies"]) * HARTREE_TO_EV
    }

    fragment_sections = (
        ("frgm_orbs", raw_data["fragmo"]),
        ("pol_orbs", raw_data["scfmi"]),
        ("frz_orbs", raw_data["scfmi"]["frz"]),
    )
    for prefix, section in fragment_sections:
        for key in iter_fragment_keys(section):
            index = fragment_index(key)
            orbitals[f"{prefix}_{index}"] = (
                pad_staggered(section[key]["orbital_energies"]) * HARTREE_TO_EV
            )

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
    json_path = data_root / "json_data_eda" / f"perovskite_{spec.key}.json"
    mulliken_path = data_root / "mulliken_data" / f"{spec.key}_mulliken_by_frgm.npy"

    raw_data = load_json(json_path)
    kpoints, orbitals = extract_orbitals(raw_data)
    mulliken_populations = np.load(mulliken_path)

    if mulliken_populations.shape[0] != len(spec.homo_indices):
        raise ValueError(
            f"{mulliken_path} has {mulliken_populations.shape[0]} fragments, "
            f"but {spec.key} is configured for {len(spec.homo_indices)}."
        )

    return MaterialData(
        spec=spec,
        kpoints=kpoints,
        kpath=select_kpath(kpoints, path_tolerance),
        orbitals=orbitals,
        charge_transfer_band_pairs=select_charge_transfer_bands(
            mulliken_populations, spec.n_occupied
        ),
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

    for x_position in special_distances:
        ax.axvline(x_position, color="k", lw=0.25, zorder=0, alpha=0.6)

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

    ax.set_xticks(special_distances)
    ax.set_xticklabels(K_PATH_LABELS)
    ax.set_xlim(special_distances[0], special_distances[-1])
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


def plot_material_panels(axes: Sequence, material: MaterialData) -> tuple[np.ndarray, list]:
    """Plot all four band panels for a material and return full-BZ gap data."""

    if len(axes) != len(PLOT_STAGES):
        raise ValueError(f"Expected {len(PLOT_STAGES)} axes, got {len(axes)}.")

    gaps: list[float] = []
    line_handles: list = []
    path_indices = material.kpath.indices

    for stage_index, stage in enumerate(PLOT_STAGES):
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


def plot_stacked_gap_bars(
    ax, data: np.ndarray, color_cycle: Sequence[str], group_gap: float = 0.125
):
    """Plot signed stacked bars for the gap decomposition panel."""

    data = np.asarray(data, dtype=float)
    n_rows, _ = data.shape
    x_positions = np.arange(n_rows)
    bar_width = 1.0 - group_gap
    if not 0.0 < bar_width <= 1.0:
        raise ValueError("group_gap must be in [0, 1).")

    for row_index, values in enumerate(data):
        negative_columns = [col for col, value in enumerate(values) if value < 0.0]
        positive_columns = [col for col, value in enumerate(values) if value > 0.0]

        bottom = 0.0
        for column in negative_columns:
            value = values[column]
            ax.bar(
                x_positions[row_index] - bar_width / 4.0,
                value,
                bottom=bottom,
                width=bar_width / 2.0,
                color=color_cycle[column],
                zorder=-row_index,
            )
            bottom += value

        negative_total = bottom
        bottom = 0.0
        text_side_taken = False
        for column in negative_columns:
            value = values[column]
            bottom += value
            if value < -0.8:
                ax.text(
                    x_positions[row_index] - bar_width / 4.0,
                    bottom - value / 2.0 - 0.05,
                    f"{value:+2.1f}",
                    color="white",
                    ha="center",
                    va="center",
                    zorder=row_index + 5,
                )
            elif not text_side_taken:
                ax.text(
                    x_positions[row_index] - bar_width / 4.0,
                    negative_total,
                    f"{value:+2.1f}",
                    color=color_cycle[column],
                    ha="center",
                    va="top",
                )
                text_side_taken = True
            else:
                ax.text(
                    x_positions[row_index] + bar_width / 4.0,
                    negative_total,
                    f"{value:+2.1f}",
                    color=color_cycle[column],
                    ha="center",
                    va="top",
                )

        bottom = negative_total
        side_offset = 0.0
        for column in positive_columns:
            value = values[column]
            ax.bar(
                x_positions[row_index] + bar_width / 4.0,
                value,
                bottom=bottom,
                width=bar_width / 2.0,
                color=color_cycle[column],
                zorder=row_index + 1,
            )
            if value > 0.8:
                ax.text(
                    x_positions[row_index],
                    bottom + value / 2.0,
                    f"{value:+2.1f}",
                    color="white",
                    ha="left",
                    va="center",
                    zorder=row_index + 5,
                )
            else:
                ax.text(
                    x_positions[row_index] - bar_width / 4.0,
                    side_offset,
                    f"{value:+2.1f}",
                    color=color_cycle[column],
                    ha="center",
                    va="bottom",
                    zorder=row_index + 5,
                )
                side_offset += 0.8
            bottom += value

        ax.text(
            x_positions[row_index] + bar_width / 2.0,
            bottom,
            f"{sum(values):2.1f}",
            color="k",
            ha="right",
            va="bottom",
        )

    ax.axhline(0.0, color="k", zorder=0, lw=0.25)
    ax.set_xticks(x_positions)
    ax.set_xlim(-0.5, n_rows - 0.5)


def add_gap_label(
    ax,
    energy_start: float,
    energy_end: float,
    energy_reference: float,
    text_offset: float,
    arrow_offset: float,
    text_y_offset: float,
) -> None:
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
    ax.text(
        np.sum(ax.get_xlim()) / 2.0 + text_offset,
        (energy_start + energy_end - 2.0 * energy_reference) / 2.0 + text_y_offset,
        f"{(energy_start - energy_end):2.1f}",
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
    fig.text(30 / 2025, 408 / 900, "(b)", ha="left", va="bottom")
    fig.text(948 / 2025, 837 / 900, materials[0].spec.panel_label, ha="left", va="bottom")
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
    add_gap_label(top_axes[2], -direct_minus_indirect[0, 2], 0.0, 0.0, 0.27, 0.0, 0.5)
    add_gap_label(bottom_axes[2], 0.0, direct_minus_indirect[1, 2], 0.0, 0.3, 0.0, 0.0)
    add_gap_label(top_axes[3], -direct_minus_indirect[0, 3], 0.0, 0.0, 0.27, 0.0, 0.79)
    add_gap_label(bottom_axes[3], 0.0, direct_minus_indirect[1, 3], 0.0, 0.3, 0.0, 0.65)

    bar_values = np.concatenate((SOC_CORRECTIONS, staged_contributions), axis=1)
    plot_stacked_gap_bars(gap_ax, bar_values, GAP_COMPONENT_COLORS)
    gap_ax.set_ylabel("Band Gap (eV)", labelpad=0)
    gap_ax.set_xticklabels(GAP_BAR_LABELS)
    gap_ax.yaxis.set_major_locator(MultipleLocator(3))
    gap_ax.yaxis.set_minor_locator(MultipleLocator(1))
    gap_ax.set_ylim(-4.25, 3.5)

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
    legend_ax.legend(
        legend_handles,
        legend_labels,
        loc="center right",
        ncol=1,
        frameon=False,
        columnspacing=0.35,
        alignment="right",
        handletextpad=0.3,
        bbox_to_anchor=(1.05, 0.5),
    )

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
        print(
            "  CT band pairs for first two fragments: "
            f"{material.charge_transfer_band_pairs[:2].tolist()}"
        )

    _, staged_contributions = compute_gap_decomposition(gaps_by_material)
    bar_values = np.concatenate((SOC_CORRECTIONS, staged_contributions), axis=1)
    print("Gap decomposition rows:", ", ".join(GAP_BAR_LABELS))
    print("Columns:", ", ".join(label.replace("\n", " ") for label in GAP_COMPONENT_LABELS))
    print(np.array2string(bar_values, precision=3, suppress_small=False))


def compute_gap_data_without_plotting(material: MaterialData) -> tuple[np.ndarray, list]:
    """Compute the same full-BZ gap data as plot_material_panels without Matplotlib."""

    gaps: list[float] = []
    for stage in PLOT_STAGES:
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

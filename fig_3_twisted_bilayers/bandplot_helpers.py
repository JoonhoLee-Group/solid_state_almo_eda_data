from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.axes import Axes
from matplotlib.ticker import MultipleLocator
import matplotlib.patches as patches

from config_moire_eda import (
    COLORS,
    COLORS_PLOT,
    FONT_SIZE,
    KPATH_MATCH_ATOL,
    KPATH_POINTS,
    PATH_LABELS,
)


PERIODIC_IMAGE_OFFSETS = np.array(
    np.meshgrid(
        (-1.0, 0.0, 1.0),
        (-1.0, 0.0, 1.0),
        (-1.0, 0.0, 1.0),
        indexing="ij",
    )
).reshape(3, -1).T


def _warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def setup_matplotlib_rc() -> None:
    rc("text", usetex=True)
    rc("font", family="serif")
    plt.rcParams["font.size"] = FONT_SIZE


@dataclass(frozen=True)
class KPathSpec:
    kpts: np.ndarray               # (N, 3)
    distances: np.ndarray          # (N,)
    tick_positions: np.ndarray     # (n_ticks,)
    tick_labels: list[str]         # (n_ticks,)


def _point_to_segment_distance(
    points: np.ndarray, start: np.ndarray, end: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Distance and fractional position along a path segment, including images."""

    vector = end - start
    denominator = float(np.dot(vector, vector))
    best_distances = np.full(points.shape[0], np.inf, dtype=float)
    best_t = np.zeros(points.shape[0], dtype=float)

    wrapped_points = np.mod(points, 1.0)
    for offset in PERIODIC_IMAGE_OFFSETS:
        image_points = wrapped_points + offset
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


def _cumulative_tick_positions(path_points: np.ndarray) -> np.ndarray:
    tick_positions = [0.0]
    cumulative = 0.0
    for start, end in zip(path_points[:-1], path_points[1:]):
        cumulative += float(np.linalg.norm(end - start))
        tick_positions.append(cumulative)
    return np.asarray(tick_positions, dtype=float)


def build_kpath_spec(
    source_kpoints: np.ndarray | None = None,
    *,
    tol: float = KPATH_MATCH_ATOL,
) -> KPathSpec:
    """Build a plotting path from actual calculated k-points on Γ-M-K-Γ."""

    path_points = np.asarray(KPATH_POINTS, dtype=float)
    tick_positions = _cumulative_tick_positions(path_points)

    if source_kpoints is None or len(source_kpoints) == 0:
        return KPathSpec(
            kpts=path_points.copy(),
            distances=tick_positions.copy(),
            tick_positions=tick_positions,
            tick_labels=list(PATH_LABELS),
        )

    source_kpoints = np.asarray(source_kpoints, dtype=float)
    selected_kpts: list[np.ndarray] = []
    selected_distances: list[float] = []
    cumulative = 0.0

    for start, end in zip(path_points[:-1], path_points[1:]):
        segment_length = float(np.linalg.norm(end - start))
        distances, t_raw = _point_to_segment_distance(source_kpoints, start, end)
        on_segment = (
            (distances <= tol)
            & (t_raw >= -tol)
            & (t_raw <= 1.0 + tol)
        )
        candidate_indices = np.where(on_segment)[0]

        if candidate_indices.size == 0:
            _warn(f"No calculated k-points found on path segment {start} -> {end}.")
            cumulative += segment_length
            continue

        order = np.lexsort((distances[candidate_indices], t_raw[candidate_indices]))
        for index in candidate_indices[order]:
            t_clipped = float(np.clip(t_raw[index], 0.0, 1.0))
            path_distance = cumulative + t_clipped * segment_length
            if any(abs(path_distance - old) <= tol for old in selected_distances):
                continue
            selected_kpts.append(start + t_clipped * (end - start))
            selected_distances.append(path_distance)

        cumulative += segment_length

    if not selected_kpts:
        raise ValueError("No calculated k-points could be matched to the configured path.")

    return KPathSpec(
        kpts=np.asarray(selected_kpts, dtype=float),
        distances=np.asarray(selected_distances, dtype=float),
        tick_positions=tick_positions,
        tick_labels=list(PATH_LABELS),
    )


def plot_band_data(
    ax: Axes,
    kspec: KPathSpec,
    energies: np.ndarray,
    *,
    color: str,
    homo_idx: int,
    lt_gap: float = 1,
    marker: str = "o",
    ls: str = "-",
) -> None:
    """
    Plot the HOMO/LUMO pair, skipping rows that are all-NaN.
    """
    energies = np.asarray(energies, dtype=float)
    if energies.ndim != 2 or energies.shape[0] != len(kspec.kpts):
        _warn(
            "plot_band_data: expected energies shape "
            f"(N, n_bands) with N={len(kspec.kpts)}; got {energies.shape}"
        )
        return
    if energies.shape[1] <= homo_idx + 1:
        _warn(
            "plot_band_data: not enough bands for "
            f"homo_idx={homo_idx}: got {energies.shape[1]}"
        )
        return

    mask = ~np.all(np.isnan(energies), axis=1)
    x = kspec.distances[mask]
    e = energies[mask]

    lumo_idx = homo_idx + 1

    # HOMO + LUMO
    for band in (homo_idx, lumo_idx):
        ax.plot(
            x,
            e[:, band],
            c=color,
            lw=lt_gap,
            linestyle=ls,
            marker=marker,
            markersize=0.75,
        )

    for xp in kspec.tick_positions:
        ax.axvline(xp, color="k", lw=0.5, zorder=0, alpha=0.6)

    ax.set_xticks(kspec.tick_positions)
    ax.set_xticklabels(kspec.tick_labels)
    ax.set_xlim(kspec.distances[0], kspec.distances[-1])


def plot_data_panel(
    ax: Axes | None,
    kspec: KPathSpec,
    eda: dict,
    *,
    homo_idx_frag0: int,
    homo_idx_frag1: int,
    draw: bool = True,
) -> list[float]:
    """
    Computes (and optionally plots) the gap contributions for:
      [frgm, frz, pol, ct]

    Energy referencing:
      - frgm/frz/pol: both fragments share reference; subtract vbm_max over both fragments.
      - ct: subtract its own VBM so CT VBM is at 0.
    """
    def get2(key0: str, key1: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        a0 = eda.get(key0, None)
        a1 = eda.get(key1, None)
        if not (isinstance(a0, np.ndarray) and isinstance(a1, np.ndarray)):
            return None, None
        return a0, a1

    gaps: list[float] = []
    templates = [
        (
            "frgm_orbs_0", "frgm_orbs_1", COLORS_PLOT[0],
            0.75, "v", "o", "-", "--", homo_idx_frag0, homo_idx_frag1,
        ),
        (
            "frz_orbs_0", "frz_orbs_1", COLORS_PLOT[1],
            0.75, "v", "o", "-", "--", homo_idx_frag0, homo_idx_frag1,
        ),
        (
            "pol_orbs_0", "pol_orbs_1", COLORS_PLOT[2],
            0.75, "v", "o", "-", "--", homo_idx_frag0, homo_idx_frag1,
        ),
    ]

    for key0, key1, color, lw, m0, m1, ls0, ls1, h0, h1 in templates:
        en0, en1 = get2(key0, key1)
        if en0 is None or en1 is None:
            gaps.append(np.nan)
            if draw:
                _warn(f"Missing '{key0}' or '{key1}' in merged data.")
            continue
        if en0.shape[1] <= h0 + 1 or en1.shape[1] <= h1 + 1:
            gaps.append(np.nan)
            _warn(f"Not enough bands for {key0}/{key1} with HOMO indices ({h0},{h1}).")
            continue

        vbm0 = np.nanmax(en0[:, h0])
        vbm1 = np.nanmax(en1[:, h1])
        vbm_max = float(np.nanmax([vbm0, vbm1]))

        cbm0 = float(np.nanmin(en0[:, h0 + 1]))
        cbm1 = float(np.nanmin(en1[:, h1 + 1]))
        cbm_min = float(np.nanmin([cbm0, cbm1]))

        gap = cbm_min - vbm_max
        gaps.append(gap)

        if draw and ax is not None:
            en0s = en0.copy() - vbm_max
            en1s = en1.copy() - vbm_max
            plot_band_data(
                ax, kspec, en0s, color=color, homo_idx=h0,
                lt_gap=lw, marker=m0, ls=ls0,
            )
            plot_band_data(
                ax, kspec, en1s, color=color, homo_idx=h1,
                lt_gap=lw, marker=m1, ls=ls1,
            )

    # CT
    ct = eda.get("ct_orbs", None)
    gap_ct = np.nan
    if isinstance(ct, np.ndarray) and ct.ndim == 2:
        ct_h = homo_idx_frag0 + homo_idx_frag1 + 1
        if ct.shape[1] > ct_h + 1:
            vb = ct[:, ct_h]
            cb = ct[:, ct_h + 1]
            gap_ct = float(np.nanmin(cb) - np.nanmax(vb))

            if draw and ax is not None and gap_ct > 0:
                ct_shift = float(np.nanmax(vb))
                plot_band_data(
                    ax, kspec, ct - ct_shift,
                    color=COLORS_PLOT[3], homo_idx=ct_h, lt_gap=0.75,
                    marker="*", ls="-.",
                )
        else:
            _warn(f"CT present but not enough bands for CT HOMO index {ct_h}.")
    gaps.append(gap_ct)

    if draw and ax is not None:
        ax.grid(False)

    return gaps


def stackplot_bar(
    ax: Axes,
    x: np.ndarray,
    *ys: np.ndarray,
    width: float = 0.8,
    colors: list[str] | None = None,
    labels: Iterable[str] = (),
    baseline: str = "zero",
    bar_kwargs: dict | None = None,
    connector_kwargs: dict | None = None,
    **kwargs,
):
    """
    Stacked bars with trapezoidal connectors between neighboring bars.
    """
    if baseline != "zero":
        raise NotImplementedError("Only baseline='zero' supported here.")

    x = np.asarray(x, dtype=float).ravel()
    y_arrs = [np.asarray(y, dtype=float).ravel() for y in ys]
    n = x.size
    if any(y.size != n for y in y_arrs):
        raise ValueError("All y arrays must have the same length as x.")

    order = np.argsort(x)
    x = x[order]
    y_arrs = [y[order] for y in y_arrs]

    m = len(y_arrs)
    if colors is None:
        colors = [next(ax._get_lines.prop_cycler)["color"] for _ in range(m)]
    else:
        colors = list(colors[:m])

    bar_style = dict(kwargs)
    conn_style = dict(kwargs)
    if bar_kwargs:
        bar_style.update(bar_kwargs)
    if connector_kwargs:
        conn_style.update(connector_kwargs)

    half_w = width / 2.0
    xL = x - half_w
    xR = x + half_w

    # 1) stacked bars
    bottom = np.zeros(n, dtype=float)
    bar_containers = []
    for y, c in zip(y_arrs, colors):
        bc = ax.bar(x, y, width=width, bottom=bottom, color=c, align="center", **bar_style)
        bar_containers.append(bc)
        bottom = bottom + y

    # 2) trapezoidal connectors
    connector_collections = []
    if n >= 2:
        for i in range(n - 1):
            left = xR[i]
            right = xL[i + 1]
            if right <= left:
                continue
            x_gap = np.array([left, right], dtype=float)
            ys_gap = [np.array([y[i], y[i + 1]], dtype=float) for y in y_arrs]
            cols = ax.stackplot(
                x_gap, *ys_gap,
                colors=colors,
                labels=["_nolegend_"] * m,
                baseline="zero",
                alpha=0.5,
                **conn_style,
            )
            connector_collections.append(cols)

    return {"bars": bar_containers, "connectors": connector_collections}


def get_x_right(fig: plt.Figure, ax: Axes, text_obj) -> float:
    """
    Convert right edge of a Text object's bounding box from display coords to data coords.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = text_obj.get_window_extent(renderer=renderer)
    x_right_display = bbox.x1
    _, y_data = text_obj.get_position()
    y_display = ax.transData.transform((0, y_data))[1]
    x_right_data = ax.transData.inverted().transform((x_right_display, y_display))[0]
    return float(x_right_data)


def annotate_gap_bars(
    fig: plt.Figure,
    ax: Axes,
    x: np.ndarray,
    gaps_terms: np.ndarray,
    gaps_cum: np.ndarray,
    *,
    last_term_color: str = "white",
    total_color: str = "k",
    term_colors=None,
) -> None:
    """
    Adds +x.xx labels for each stacked term and a total at the right of the last term.
    Expects:
      gaps_terms shape (n_terms, n_bars)
      gaps_cum   shape (n_terms, n_bars) where row j is cumulative top after term j

    If a segment is too short to fit the text vertically, the label is moved to a
    stack just above the bar. Those 'above' labels are colored with the color
    of the bar segment they represent (from `term_colors`).
    """
    x = np.asarray(x, dtype=float)
    n_terms, n_bars = gaps_terms.shape

    if term_colors is None:
        term_colors = [last_term_color] * n_terms

    renderer = fig.canvas.get_renderer()
    dummy_text = ax.text(0, 0, "+0.00")
    bbox = dummy_text.get_window_extent(renderer=renderer)
    dummy_text.remove()

    # Convert pixels to data units in y-direction
    y0_disp = ax.transData.transform((0, 0))[1]
    y1_disp = ax.transData.transform((0, 1))[1]
    pix_per_data_y = abs(y1_disp - y0_disp) if y1_disp != y0_disp else 1.0
    text_h_data = bbox.height / pix_per_data_y

    # Make the stack sit very close to the top of the bar
    stack_pad = 0.1 * text_h_data           # distance between bar-top and first label
    inter_label_pad = 0.1 * text_h_data     # distance between stacked labels
    min_seg_height_for_inside = 0.8 * text_h_data

    for i in range(n_bars):
        y_base = 0.0
        last_text = None

        # labels that are too tall for their segment will be stacked above the bar
        # store: (val, bar_color_for_label)
        above_labels = []
        short_label_count = 0

        for j in range(n_terms):
            val = gaps_terms[j, i]
            if not np.isfinite(val):
                continue

            seg_height = gaps_terms[j, i]
            # color used *inside* the bar
            inside_color = "white" if j != n_terms - 1 else last_term_color
            # color that represents the bar segment itself
            bar_color = term_colors[j]

            if short_label_count and abs(seg_height) <= min_seg_height_for_inside:
                # Segment too short: move label above bar, use bar's own color
                above_labels.append((val, bar_color))
            else:
                # Draw inside bar, near the bottom of segment
                y_text = y_base + 0.05 * np.sign(seg_height) * text_h_data
                if (y_text > 1):
                    y_text -= text_h_data/6
                last_text = ax.text(
                    x[i],
                    y_text,
                    f"{val:+3.2f}",
                    color=inside_color,
                    ha="center",
                    va="bottom" if seg_height >= 0 else "top",
                )
            if abs(seg_height) <= min_seg_height_for_inside:
                short_label_count += 1

            # Advance base to the top of this term
            y_base = gaps_cum[j, i]

        # Draw any deferred labels stacked just above the full bar, in bar colors
        
        if np.isfinite(gaps_cum[n_terms - 1, i]) and above_labels:
            y_top = gaps_cum[n_terms - 1, i]
            y_stack = y_top + stack_pad
            for val, bar_color in above_labels:
                last_text = ax.text(
                    x[i],
                    y_stack,
                    f"{val:+3.2f}",
                    color=bar_color,
                    ha="center",
                    va="bottom",
                )
                y_stack += text_h_data + inter_label_pad

        # total at right edge of last term label
        if last_text is not None and np.isfinite(gaps_cum[n_terms - 1, i]):
            offset = len(above_labels) * text_h_data * 1.1
            xr = get_x_right(fig, ax, last_text)
            ax.text(
                xr,
                gaps_cum[n_terms - 1, i] + offset,
                f"{gaps_cum[n_terms - 1, i]:3.2f}",
                color=total_color,
                ha="right",
                va="bottom",
            )

def make_gap_legend(ax: Axes) -> None:
    dark_grey_proxy = patches.Patch(
        facecolor=COLORS_PLOT[0],
        edgecolor=COLORS_PLOT[0],
        label="Monolayers",
    )
    blue_proxy = patches.Patch(
        facecolor=COLORS_PLOT[1],
        edgecolor=COLORS_PLOT[1],
        label="Frozen",
    )
    green_proxy = patches.Patch(
        facecolor=COLORS[4],
        edgecolor=COLORS[4],
        label="Strain+SOC",
    )

    ax.legend(
        [dark_grey_proxy, blue_proxy, green_proxy],
        ["Monolayers", "Frozen", "Strain+SOC"],
        loc="lower left",
        bbox_to_anchor=(0.1, 1.03),
        bbox_transform=ax.transAxes,
        borderaxespad=0.0,
        borderpad=0.0,
        frameon=False,
        ncols=2,
        columnspacing=0.5,
    )


def apply_common_axis_formatting(ax_band0: Axes, axes_band: list[Axes], axgaps: Axes) -> None:
    # Top row
    for ax in axes_band[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_ylabel(None)

    ax_band0.set_ylim(-1, 2.25)
    ax_band0.yaxis.set_major_locator(MultipleLocator(1.0))
    ax_band0.yaxis.set_minor_locator(MultipleLocator(0.25))

    # Bottom row
    axgaps.yaxis.set_major_locator(MultipleLocator(0.5))
    axgaps.yaxis.set_minor_locator(MultipleLocator(0.1))

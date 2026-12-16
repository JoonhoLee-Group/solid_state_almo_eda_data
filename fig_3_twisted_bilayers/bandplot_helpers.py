from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.axes import Axes
from matplotlib.colors import to_hex, to_rgb
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MultipleLocator
import matplotlib.patches as patches

from config_moire_eda import (
    BAND_LINEWIDTH,
    BAND_OFFSETS,
    BAND_MARKERSIZE,
    COLORS,
    COLORS_PLOT,
    FONT_SIZE,
    GAP_ABOVE_LABEL_STEP,
    GAP_BASE_LABEL_DROP,
    GAP_CONNECTOR_ALPHA,
    GAP_INSIDE_LABEL_MIN,
    GAP_LABEL_MIN_GAP,
    GAP_NEG_HATCH,
    GAP_NEG_HATCH_LW,
    GAP_NEG_LABEL_PAD,
    GAP_SHORT_LABEL_DROP,
    GAP_YTICKS,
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
    lt_gap: float = BAND_LINEWIDTH,
    marker: str = "o",
    ls: str = "-",
) -> None:
    """
    Plot the bands at BAND_OFFSETS relative to homo_idx, skipping rows that are all-NaN.
    """
    energies = np.asarray(energies, dtype=float)
    if energies.ndim != 2 or energies.shape[0] != len(kspec.kpts):
        _warn(
            "plot_band_data: expected energies shape "
            f"(N, n_bands) with N={len(kspec.kpts)}; got {energies.shape}"
        )
        return
    wanted = [homo_idx + off for off in BAND_OFFSETS]
    bands = [b for b in wanted if 0 <= b < energies.shape[1]]
    if not bands:
        _warn(
            "plot_band_data: no requested band is in range for "
            f"homo_idx={homo_idx} with offsets {tuple(BAND_OFFSETS)}; "
            f"got {energies.shape[1]} bands"
        )
        return
    if len(bands) != len(wanted):
        _warn(
            f"plot_band_data: only {len(bands)} of {len(wanted)} requested bands are "
            f"available for homo_idx={homo_idx} ({energies.shape[1]} bands total)"
        )

    mask = ~np.all(np.isnan(energies), axis=1)
    x = kspec.distances[mask]
    e = energies[mask]

    for band in bands:
        ax.plot(
            x,
            e[:, band],
            c=color,
            lw=lt_gap,
            linestyle=ls,
            marker=marker,
            markersize=BAND_MARKERSIZE,
        )

    for xp in kspec.tick_positions:
        ax.axvline(xp, color="k", lw=0.5, zorder=0, alpha=0.6)

    ax.set_xticks(kspec.tick_positions)
    ax.set_xticklabels(kspec.tick_labels)
    # Span the whole Gamma-M-K-Gamma path, not just the sampled points, so every
    # high-symmetry label stays on the axis however sparsely the path is sampled.
    ax.set_xlim(kspec.tick_positions[0], kspec.tick_positions[-1])


PHASE_ORBITAL_KEYS = {
    "frgm": ("frgm_orbs_0", "frgm_orbs_1"),
    "frz":  ("frz_orbs_0", "frz_orbs_1"),
    "pol":  ("pol_orbs_0", "pol_orbs_1"),
    "ct":   ("ct_orbs", None),
}


def phase_band_edges(
    eda: dict, *, homo_idx_frag0: int, homo_idx_frag1: int
) -> dict[str, dict[str, float]]:
    """Band edges of each EDA phase on the raw, unshifted energy scale.

    Per phase: "vbm"/"cbm" are the band extrema that define the gap, and "lo"/"hi" are
    the full vertical extent of the HOMO and LUMO bands over the k-path, which is what
    has to fit on the axis once the phases are no longer each pinned at zero.
    """
    edges: dict[str, dict[str, float]] = {}

    for phase, (key0, key1) in PHASE_ORBITAL_KEYS.items():
        if phase == "ct":
            arr = eda.get(key0)
            if not (isinstance(arr, np.ndarray) and arr.ndim == 2):
                continue
            h = homo_idx_frag0 + homo_idx_frag1 + 1
            if arr.shape[1] <= h + 1:
                continue
            pairs = [(arr, h)]
        else:
            a0, a1 = eda.get(key0), eda.get(key1)
            if not (isinstance(a0, np.ndarray) and isinstance(a1, np.ndarray)):
                continue
            if a0.shape[1] <= homo_idx_frag0 + 1 or a1.shape[1] <= homo_idx_frag1 + 1:
                continue
            pairs = [(a0, homo_idx_frag0), (a1, homo_idx_frag1)]

        vb = [p[:, h] for p, h in pairs]
        cb = [p[:, h + 1] for p, h in pairs]
        # lo/hi must span every band actually drawn, not just HOMO and LUMO, or the
        # derived axis clips whatever BAND_OFFSETS adds (e.g. LUMO+1).
        drawn = [p[:, h + off] for p, h in pairs for off in BAND_OFFSETS
                 if 0 <= h + off < p.shape[1]]
        with np.errstate(invalid="ignore"):
            edges[phase] = {
                "vbm": float(np.nanmax([np.nanmax(v) for v in vb])),
                "cbm": float(np.nanmin([np.nanmin(c) for c in cb])),
                "lo":  float(np.nanmin([np.nanmin(b) for b in drawn])),
                "hi":  float(np.nanmax([np.nanmax(b) for b in drawn])),
            }

    return edges


def plot_data_panel(
    ax: Axes | None,
    kspec: KPathSpec,
    eda: dict,
    *,
    homo_idx_frag0: int,
    homo_idx_frag1: int,
    draw: bool = True,
    energy_ref: float | None = None,
) -> list[float]:
    """
    Computes (and optionally plots) the gap contributions for:
      [frgm, frz, pol, ct]

    Energy referencing:
      - energy_ref is None: every phase is pinned at its own VBM, so each phase's VBM is
        drawn at 0 and only the gaps can be compared between phases.
      - energy_ref given: every phase is shifted by that one number instead, so the bands
        move between phases and the shifts are visible. Within a phase the two fragments
        always share a reference either way, which is what preserves the type-II offset.

    The returned gaps are differences taken inside a single phase, so they do not depend
    on the referencing at all.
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
            BAND_LINEWIDTH * 1.5, "v", "o", "-", "--", homo_idx_frag0, homo_idx_frag1,
        ),
        (
            "frz_orbs_0", "frz_orbs_1", COLORS_PLOT[1],
            BAND_LINEWIDTH, "v", "o", "-", "--", homo_idx_frag0, homo_idx_frag1,
        ),
        (
            "pol_orbs_0", "pol_orbs_1", COLORS_PLOT[2],
            BAND_LINEWIDTH, "v", "o", "-", "--", homo_idx_frag0, homo_idx_frag1,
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
            shift = vbm_max if energy_ref is None else energy_ref
            en0s = en0.copy() - shift
            en1s = en1.copy() - shift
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
                ct_shift = float(np.nanmax(vb)) if energy_ref is None else energy_ref
                plot_band_data(
                    ax, kspec, ct - ct_shift,
                    color=COLORS_PLOT[3], homo_idx=ct_h, lt_gap=BAND_LINEWIDTH,
                    marker="*", ls="-.",
                )
        else:
            _warn(f"CT present but not enough bands for CT HOMO index {ct_h}.")
    gaps.append(gap_ct)

    if draw and ax is not None:
        ax.grid(False)

    return gaps


def lighten(color: str, amount: float) -> str:
    """Mix a color with white. amount = 0 leaves it, amount = 1 returns white."""
    r, g, b = to_rgb(color)
    return to_hex((r + (1.0 - r) * amount,
                   g + (1.0 - g) * amount,
                   b + (1.0 - b) * amount))


def clip_stroke_inside(ax: Axes, artist, vertices) -> None:
    """Clip an artist to its own outline, so a doubled stroke stays inside it.

    Matplotlib centers an edge on the outline, so half of it lies outside the shape and
    over whatever the shape is drawn on. Clipping to the shape removes that outer half;
    the caller compensates by stroking at twice the intended width.
    """
    verts = np.asarray(vertices, dtype=float)
    codes = ([MplPath.MOVETO] + [MplPath.LINETO] * (len(verts) - 2)
             + [MplPath.CLOSEPOLY])
    artist.set_clip_path(MplPath(verts, codes), transform=ax.transData)


def _hatch_overlay(ax: Axes, res: dict, row: int, color: str) -> None:
    """Redraw one stacked row as an unfilled hatched overlay in `color`.

    Used for a term that is negative everywhere: the bar hangs from that value, the
    segments above it start at the same place, and the hatch marks the part of the stack
    the term takes away rather than adding a section of its own. zorder puts it over the
    bars (1) and under the labels (3).
    """
    for patch in res["bars"][row].patches:
        x0, y0 = patch.get_x(), patch.get_y()
        x1, y1 = x0 + patch.get_width(), y0 + patch.get_height()
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        patch.set_facecolor("none")
        patch.set_hatch(GAP_NEG_HATCH)
        patch.set_edgecolor(color)
        patch.set_linewidth(2.0 * GAP_NEG_HATCH_LW)
        patch.set_zorder(2.5)
        clip_stroke_inside(ax, patch,
                           [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])

    # Connector hatch color: see GAP_CONNECTOR_ALPHA in the config.
    for cols in res["connectors"]:
        coll = cols[row]
        coll.set_facecolor("none")
        coll.set_hatch(GAP_NEG_HATCH)
        coll.set_alpha(1.0)
        coll.set_edgecolor(lighten(color, GAP_CONNECTOR_ALPHA))
        coll.set_linewidth(2.0 * GAP_NEG_HATCH_LW)
        coll.set_zorder(2.5)
        paths = coll.get_paths()
        if paths:
            coll.set_clip_path(paths[0], transform=ax.transData)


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
    hatch_rows: Iterable[int] = (),
    **kwargs,
):
    """
    Stacked bars with trapezoidal connectors between neighboring bars.

    A NaN is a term that has not been calculated: it takes up no height and the stack
    carries on above it, so a bar shows exactly the terms it has. Rows listed in
    `hatch_rows` are redrawn as unfilled hatched overlays in their own color.
    """
    if baseline != "zero":
        raise NotImplementedError("Only baseline='zero' supported here.")

    x = np.asarray(x, dtype=float).ravel()
    y_arrs = [np.nan_to_num(np.asarray(y, dtype=float).ravel(), nan=0.0) for y in ys]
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

    res = {"bars": bar_containers, "connectors": connector_collections}

    for row in hatch_rows:
        _hatch_overlay(ax, res, row, colors[row])

    return res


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


def _inside_label_spans(gaps_terms, gaps_cum, i, below_zero_rows,
                        min_seg_height, text_h) -> dict[int, tuple[str, float, float]]:
    """Where each of bar `i`'s labels goes: {row: (mode, lo, hi)}.

    Working up the bar, a section at least `min_seg_height` tall holds its own label
    ("section"). The first one that does not ends the run: that section and everything
    above it are treated as one region, and if the region is at least a label tall, the
    label of its *lowest* section is centered on the whole of it ("merged") -- the
    lower term is the one worth reading in place, and centering keeps it off both edges.
    Every section above that, and everything else, goes in the stack over the bar.

    So with polarization and charge transfer on top: both label themselves when both
    sections are tall enough; when only one label will fit between them it is
    polarization's, centered on the pair; when not even one fits, both go above.
    """
    rows = [j for j in range(gaps_terms.shape[0])
            if np.isfinite(gaps_terms[j, i]) and j not in below_zero_rows]

    def bottom(j):
        return gaps_cum[j, i] - gaps_terms[j, i]

    spans: dict[int, tuple[str, float, float]] = {}
    for k, j in enumerate(rows):
        if abs(gaps_terms[j, i]) >= min_seg_height:
            spans[j] = ("section", bottom(j), gaps_cum[j, i])
            continue
        lo, hi = bottom(j), gaps_cum[rows[-1], i]
        if hi - lo >= text_h:
            spans[j] = ("merged", lo, hi)
        break

    return spans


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
    below_zero_rows: Iterable[int] = (),
    last_term_nudge: float = 0.0,
    show_total: bool = True,
) -> None:
    """
    Adds +x.xx labels for each stacked term and a total at the right of the last term.
    Expects:
      gaps_terms shape (n_terms, n_bars)
      gaps_cum   shape (n_terms, n_bars) where row j is cumulative top after term j

    If a segment is too short to fit the text vertically, the label is moved to a
    stack just above the bar, unless _inside_label_spans merges it with the sections
    above. Those 'above' labels are colored with the color
    of the bar segment they represent (from `term_colors`).

    A row in `below_zero_rows` hangs under the axis zero rather than sitting in the
    stack, so its label goes in one row beneath the deepest of those boxes, in the
    term's color: inside the box it would be white on the box's own hatch.
    `last_term_nudge`, in label heights, drops the last term's in-bar label towards the
    bottom of its section, for a section no taller than the label itself.
    `show_total=False` leaves off the total, for a panel showing only some of the terms.
    """
    x = np.asarray(x, dtype=float)
    n_terms, n_bars = gaps_terms.shape

    if term_colors is None:
        term_colors = [last_term_color] * n_terms

    renderer = fig.canvas.get_renderer()
    dummy_text = ax.text(0, 0, "+0.00")
    bbox = dummy_text.get_window_extent(renderer=renderer)
    dummy_text.remove()

    y0_disp = ax.transData.transform((0, 0))[1]
    y1_disp = ax.transData.transform((0, 1))[1]
    pix_per_data_y = abs(y1_disp - y0_disp) if y1_disp != y0_disp else 1.0
    text_h_data = bbox.height / pix_per_data_y


    stack_pad = 0.1 * text_h_data           # distance between bar-top and first label
    label_step = GAP_ABOVE_LABEL_STEP * text_h_data   # pitch of the stacked labels
    min_seg_height_for_inside = GAP_INSIDE_LABEL_MIN * text_h_data

    below_zero_rows = set(below_zero_rows)
    below_zero_labels: list[tuple[float, float, str]] = []

    for i in range(n_bars):
        y_base = 0.0
        last_text = None
        label_spans = _inside_label_spans(
            gaps_terms, gaps_cum, i, below_zero_rows,
            min_seg_height_for_inside, text_h_data,
        )

        # labels that are too tall for their segment will be stacked above the bar
        # store: (val, bar_color_for_label)
        above_labels = []
        in_bar_labels = []      # (text, y) bottom-up, for the de-collision pass below

        for j in range(n_terms):
            val = gaps_terms[j, i]
            if not np.isfinite(val):
                # a term this calculation has not reached: no section, no label
                y_base = gaps_cum[j, i]
                continue

            if j in below_zero_rows:
                below_zero_labels.append((x[i], val, term_colors[j]))
                y_base = gaps_cum[j, i]
                continue

            seg_height = gaps_terms[j, i]
            inside_color = "white" if j != n_terms - 1 else last_term_color
            bar_color = term_colors[j]

            if j not in label_spans:
                # No room for it in the bar: move the label above, in the bar's color
                above_labels.append((val, bar_color))
            else:
                mode, span_lo, span_hi = label_spans[j]
                if mode == "merged":
                    # Centered on the shared boundary; the "+" center is at the box
                    # midpoint in this font.
                    y_text = gaps_cum[j, i] - 0.5 * text_h_data
                elif abs(seg_height) < text_h_data:
                    # Centered on a section too short to contain it, so the overflow is
                    # shared with the sections above and below instead of all going over
                    # the top edge, then dropped a little to clear the label above.
                    y_text = (0.5 * (span_lo + span_hi - text_h_data)
                              - GAP_SHORT_LABEL_DROP * text_h_data)
                else:
                    # Lifted a little off the section's own bottom edge, except for the
                    # lowest section, whose label is set from the axis zero: there it is
                    # dropped instead, so the digits sit on the line rather than the
                    # font's descent space.
                    lift = (-GAP_BASE_LABEL_DROP if abs(y_base) < 1e-12
                            else 0.05 * np.sign(seg_height))
                    y_text = y_base + lift * text_h_data
                    if j == n_terms - 1:
                        y_text -= last_term_nudge * text_h_data
                last_text = ax.text(
                    x[i],
                    y_text,
                    f"{val:+3.2f}",
                    color=inside_color,
                    ha="center",
                    va="bottom" if seg_height >= 0 else "top",
                )
                if seg_height >= 0:
                    in_bar_labels.append((last_text, y_text))

            y_base = gaps_cum[j, i]

        # A section no taller than its own label overflows the top of it, so the next
        # label up has to start above that overflow rather than at its own section's
        # edge. Walking bottom-up, each label is lifted clear of the one below it.
        prev_top = None
        for txt, y in in_bar_labels:
            if prev_top is not None and y < prev_top:
                y = prev_top
                txt.set_position((txt.get_position()[0], y))
            prev_top = y + (1.0 + GAP_LABEL_MIN_GAP) * text_h_data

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
                y_stack += label_step

        # total at right edge of last term label
        if show_total and last_text is not None and np.isfinite(gaps_cum[n_terms - 1, i]):
            offset = len(above_labels) * label_step
            xr = get_x_right(fig, ax, last_text)
            ax.text(
                xr,
                gaps_cum[n_terms - 1, i] + offset,
                f"{gaps_cum[n_terms - 1, i]:3.2f}",
                color=total_color,
                ha="right",
                va="bottom",
            )

    _draw_below_zero_labels(ax, below_zero_labels)

def _draw_below_zero_labels(ax: Axes, labels, pad: float = GAP_NEG_LABEL_PAD) -> None:
    """One aligned row of labels under the deepest below-zero box."""
    if not labels:
        return
    deepest = min(val for _, val, _ in labels)
    y = min(deepest, 0.0) - pad
    for x_pos, val, color in labels:
        ax.text(x_pos, y, f"{val:+3.2f}", color=color, ha="center", va="top")


def make_gap_legend(ax: Axes, labels: Iterable[str] | None = None) -> None:
    """Legend for the gap panel.

    `labels` restricts the entries to the terms actually plotted, so a stack built
    without the isolated-fragment terms does not advertise them.
    """
    available = [
        ("Monolayers", COLORS_PLOT[0]),
        ("Frozen", COLORS_PLOT[1]),
        ("Strain+SOC", COLORS[4]),
    ]
    if labels is not None:
        wanted = set(labels)
        available = [entry for entry in available if entry[0] in wanted]
    if not available:
        return

    proxies = [
        patches.Patch(facecolor=color, edgecolor=color, label=label)
        for label, color in available
    ]

    ax.legend(
        proxies,
        [label for label, _ in available],
        loc="lower left",
        bbox_to_anchor=(0.1, 1.03),
        bbox_transform=ax.transAxes,
        borderaxespad=0.0,
        borderpad=0.0,
        frameon=False,
        ncols=2,
        columnspacing=0.5,
    )


def apply_common_axis_formatting(
    ax_band0: Axes,
    axes_band: list[Axes],
    axgaps: Axes,
    band_ylim: tuple[float, float] | None = None,
    band_yticks: tuple[float, float] | None = None,
) -> None:
    # Top row
    for ax in axes_band[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_ylabel(None)

    lo, hi = band_ylim if band_ylim is not None else (-1, 2.25)
    ax_band0.set_ylim(lo, hi)

    if band_yticks is not None:
        major, minor = band_yticks
    else:
        # Aim for at most ~8 major ticks.
        span = hi - lo
        major = next(t for t in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0) if span / t <= 8)
        minor = major / 4.0
    ax_band0.yaxis.set_major_locator(MultipleLocator(major))
    ax_band0.yaxis.set_minor_locator(MultipleLocator(minor))

    # Bottom row
    gap_major, gap_minor = GAP_YTICKS
    axgaps.yaxis.set_major_locator(MultipleLocator(gap_major))
    axgaps.yaxis.set_minor_locator(MultipleLocator(gap_minor))

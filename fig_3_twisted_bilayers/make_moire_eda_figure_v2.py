"""Figure 3, v2: the gap panel split in two.

Same band row (b)-(e) and the same gap data as make_moire_eda_figure.py, but the
stacked gap panel is replaced by

  (f) one grey bar per stacking, labelled with its total band gap only, and
  (g) the frozen, polarization and charge-transfer terms of each stacking.

Everything that loads or decomposes the data is imported from make_moire_eda_figure.py,
so the two figures cannot disagree about the numbers.
"""
from __future__ import annotations

# make_moire_eda_figure sets MPLCONFIGDIR before importing matplotlib, so it has to be
# imported before pyplot is.
import make_moire_eda_figure as v1

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import blended_transform_factory

from config_moire_eda import (
    STACKINGS,
    STACKING_CONFIG,
    GAP_PANEL_SOURCE,
    MONO_LAYOUT,
    HOMO_IDX_FRAG0,
    HOMO_IDX_FRAG1,
    RESTRICT_TO_COMMON_KPOINTS,
    BAND_ALIGN_REF,
    DRAW_SP_BANDS,
    SP_BAND_COLOR,
    BAND_LINEWIDTH,
    BAND_YLIM,
    BAND_YLIM_PAD,
    BAND_YTICKS,
    TOTAL_YLIM,
    TOTAL_YTICKS,
    EDA_YLIM,
    EDA_YTICKS,
    COLORS,
    COLORS_PLOT,
    FIGSIZE,
    DPI,
    FIG_DIR,
    KPATH_MATCH_ATOL,
    GAP_INSIDE_LABEL_MIN,
    GAP_ABOVE_LABEL_STEP,
    GAP_BASE_LABEL_DROP,
)
from eda_helpers import merge_eda_dicts_along_kpath
from bandplot_helpers import (
    setup_matplotlib_rc,
    plot_band_data,
    build_kpath_spec,
    plot_data_panel,
    phase_band_edges,
    PHASE_ORBITAL_KEYS,
    stackplot_bar,
    apply_common_axis_formatting,
)

_warn = v1._warn

FIG_NAME_V2 = "figure_3_twisted_bilayers_v2.pdf"

FIGSIZE_V2 = FIGSIZE

# Height of (f) relative to (g).
GAP_F_TO_G_RATIO = 0.5

# Vertical gaps (matplotlib hspace, fractions of the mean panel height): band row to
# (f), and (f) to (g).
GAP_HSPACE_BANDS_F = 0.3
GAP_HSPACE_F_G = 0.65

# "ratio": the rows above, sized by GAP_F_TO_G_RATIO and the GAP_HSPACE_* gaps.
# "equal": band row, (f) and (g) all the same height, with the gaps between rows only
# as large as the tick labels and legends in them need (plus ROW_GAP_PAD_IN). The
# figure is drawn once to measure those, then again at the final positions.
ROW_LAYOUT = "equal"

# Relative row heights; they sum to 3.
ROW_HEIGHT_WEIGHTS = {"bands": 1.25, "f": 0.75, "g": 1.0}
ROW_GAP_PAD_IN = 0.04

# Figure margins, as fractions of the figure (v1's left/right).
MARGINS = dict(left=0.2, right=0.925, top=0.94, bottom=0.06)
BAND_WSPACE = 0.2

# Panel (f): grey bar of the total gap, capped by the interaction (FRZ + POL + CT) in
# a darker grey, so the part that differs between stackings stands out.
TOTAL_BAR_COLOR = COLORS_PLOT[0]          # "darkgray", the grey of v1's stack
INTERACTION_CAP_COLOR = "dimgray"

# Panel (g): frozen / polarization / charge transfer.
EDA_TERM_NAMES = ["Frozen", "Polarization", "Charge Transfer"]
EDA_TERM_COLORS = list(COLORS_PLOT[1:])   # same phase colors as the band curves

BARWIDTH = 2.0 / 3.0

# Gap between a bar and the label next to it, in label heights (v1's stack_pad).
ABOVE_LABEL_PAD = 0.1


def draw_band_row(fig, axes, kspec, band_eda_by_stacking):
    """Panels (b)-(e), duplicating make_moire_eda_figure.py's band row.

    Returns (gaps_top, merged_by_stacking, band_ylim).
    """
    gaps_top: list[list[float]] = []

    sp_bands = v1.load_sp_bands(kspec) if (DRAW_SP_BANDS or BAND_ALIGN_REF == "sp") else {}
    sp_vbm = np.nan
    if {"sp_orbs_0", "sp_orbs_1"} <= set(sp_bands):
        with np.errstate(invalid="ignore"):
            sp_vbm = float(np.nanmax([
                np.nanmax(sp_bands["sp_orbs_0"][:, HOMO_IDX_FRAG0]),
                np.nanmax(sp_bands["sp_orbs_1"][:, HOMO_IDX_FRAG1]),
            ]))

    merged_by_stacking = {
        s: merge_eda_dicts_along_kpath(band_eda_by_stacking[s], kspec.kpts, atol=KPATH_MATCH_ATOL)
        for s in STACKINGS if band_eda_by_stacking.get(s)
    }
    common_rows = v1.kpoint_coverage(merged_by_stacking)
    if common_rows is not None and RESTRICT_TO_COMMON_KPOINTS:
        print(f"[INFO] restricting all stackings to the {int(common_rows.sum())} shared k-points")
        merged_by_stacking = {s: v1.restrict_to_rows(m, common_rows)
                              for s, m in merged_by_stacking.items()}

    band_lo, band_hi = np.inf, -np.inf
    ref_phase_used = None

    for ax, stacking in zip(axes, STACKINGS):
        if not band_eda_by_stacking[stacking]:
            _warn(f"No usable band JSONs for stacking '{stacking}'.")
            gaps_top.append([np.nan, np.nan, np.nan, np.nan])
        else:
            merged = merged_by_stacking[stacking]
            edges = phase_band_edges(
                merged, homo_idx_frag0=HOMO_IDX_FRAG0, homo_idx_frag1=HOMO_IDX_FRAG1,
            )
            energy_ref = None
            if BAND_ALIGN_REF == "sp":
                if np.isfinite(sp_vbm):
                    energy_ref, ref_phase_used = sp_vbm, "sp"
                else:
                    _warn("No sp monolayer bands to reference against; leaving unshifted.")
                    energy_ref, ref_phase_used = 0.0, "raw (no shift)"
            elif BAND_ALIGN_REF == "raw":
                energy_ref, ref_phase_used = 0.0, "raw (no shift)"
            elif BAND_ALIGN_REF is not None and edges:
                phase = BAND_ALIGN_REF
                if phase not in edges:
                    phase = next(p for p in PHASE_ORBITAL_KEYS if p in edges)
                    _warn(f"{stacking}: no '{BAND_ALIGN_REF}' bands to reference "
                          f"against; using '{phase}' instead.")
                energy_ref, ref_phase_used = edges[phase]["vbm"], phase

            for e in edges.values():
                shift = e["vbm"] if energy_ref is None else energy_ref
                band_lo = min(band_lo, e["lo"] - shift)
                band_hi = max(band_hi, e["hi"] - shift)

            sp_shift = sp_vbm if energy_ref is None else energy_ref
            if DRAW_SP_BANDS and np.isfinite(sp_shift):
                for key, h, ls, marker in (("sp_orbs_0", HOMO_IDX_FRAG0, "-", "v"),
                                           ("sp_orbs_1", HOMO_IDX_FRAG1, "--", "o")):
                    arr = sp_bands.get(key)
                    if arr is None:
                        continue
                    plot_band_data(ax, kspec, arr - sp_shift, color=SP_BAND_COLOR,
                                   homo_idx=h, lt_gap=BAND_LINEWIDTH, marker=marker, ls=ls)
                    with np.errstate(invalid="ignore"):
                        band_lo = min(band_lo, float(np.nanmin(arr[:, h])) - sp_shift)
                        band_hi = max(band_hi, float(np.nanmax(arr[:, h + 1])) - sp_shift)

            gaps_top.append(plot_data_panel(
                ax=ax, kspec=kspec, eda=merged,
                homo_idx_frag0=HOMO_IDX_FRAG0, homo_idx_frag1=HOMO_IDX_FRAG1,
                draw=True, energy_ref=energy_ref,
            ))

        meta = STACKING_CONFIG[stacking]
        ax.text(0, 1.025, f"{meta['panel_label']} {meta['xtick']}",
                ha="left", va="bottom", transform=ax.transAxes)

    if BAND_YLIM is not None:
        band_ylim = tuple(BAND_YLIM)
    elif np.isfinite(band_lo) and np.isfinite(band_hi) and band_hi > band_lo:
        band_ylim = (band_lo - BAND_YLIM_PAD, band_hi + BAND_YLIM_PAD)
    else:
        band_ylim = None
    if band_ylim is not None:
        print(f"[INFO] band panel ylim {band_ylim[0]:.2f} .. {band_ylim[1]:.2f} eV "
              f"(reference: {ref_phase_used or BAND_ALIGN_REF})")
    return gaps_top, merged_by_stacking, band_ylim


def gap_terms(kspec, gaps_top, merged_by_stacking):
    """The v1 gap decomposition: (total per stacking, (3, n) frz/pol/ct terms).

    The total is the top of v1's stacked bar, i.e. the sum of every term it draws
    (Strain+SOC + Monolayers + Frozen + Polarization + Charge Transfer).
    """
    if GAP_PANEL_SOURCE == "band":
        Y = np.asarray(gaps_top, dtype=float).T
    elif GAP_PANEL_SOURCE == "gap":
        Y = v1.compute_gaps_from_singlefile_source(kspec)
    else:
        raise ValueError("GAP_PANEL_SOURCE must be 'band' or 'gap'")

    if not np.isfinite(Y[0, :]).any():
        raise RuntimeError(
            "No isolated-fragment orbital energies, so the frozen term (frz - frgm) "
            "cannot be formed for panel (g). Re-run with 'scf_print_frgm = true'."
        )

    row_masks = {}
    for stacking, merged in merged_by_stacking.items():
        key = next((k for k in merged if "orbs" in k), None)
        if key is not None:
            row_masks[stacking] = ~np.isnan(merged[key][:, 0])
    isolated = v1.compute_isolated_gaps_wsoc(
        kspec, row_masks=row_masks if MONO_LAYOUT == "series" else None
    )

    strain_corr = isolated - Y[0, :]
    eda = np.diff(Y, axis=0)                               # frz-frgm, pol-frz, ct-pol
    all_terms = np.vstack([strain_corr, Y[0:1, :], eda])
    total = np.nansum(all_terms, axis=0)
    total[~np.isfinite(all_terms).any(axis=0)] = np.nan
    return total, eda


def draw_total_panel(ax, x, total, interaction):
    """(f): one grey bar per stacking, labelled with its total gap.

    The top `interaction` (FRZ + POL + CT) of each bar is drawn as a darker cap, so the
    part of the gap the interlayer interaction contributes is visible against the rest.
    """
    stackplot_bar(ax, x, total - interaction, interaction,
                  colors=[TOTAL_BAR_COLOR, INTERACTION_CAP_COLOR], width=BARWIDTH)
    for xi, t in zip(x, total):
        if np.isfinite(t):
            ax.text(xi, t, f"{t:3.2f}", color="k", ha="center", va="bottom")
    ax.set_ylim(*TOTAL_YLIM)
    ax.yaxis.set_major_locator(MultipleLocator(TOTAL_YTICKS[0]))
    ax.yaxis.set_minor_locator(MultipleLocator(TOTAL_YTICKS[1]))
    ax.set_ylabel("Band Gap (eV)")

    # The grey base is everything but the interaction: the unstrained monolayers' gap,
    # with the strain and SOC corrections (v1's Monolayers + Strain+SOC segments).
    proxies = [patches.Patch(facecolor=c, edgecolor=c)
               for c in (TOTAL_BAR_COLOR, INTERACTION_CAP_COLOR)]
    ax.legend(
        proxies, ["Monolayers", r"$\Delta E_{\mathrm{gap}}$"],
        loc="lower left", bbox_to_anchor=(0.1, 1.03), bbox_transform=ax.transAxes,
        borderaxespad=0.0, borderpad=0.0, frameon=False,
        ncols=2, columnspacing=0.5,
    )


def label_eda_bars(fig, ax, x, terms, cum, colors, hatch_rows):
    """Labels for (g).

    A below-zero term (FRZ) is labelled in its color just under its own box, so the
    labels follow the bars; the gap between box and digits matches the one between a
    bar's top and the label stacked over it.
    POL and CT start inside that box and climb out of it; each one is labelled in white
    inside its section when the part of it above zero (outside the hatch) holds the
    label, and otherwise in its own color, stacked above the bar.
    """
    renderer = fig.canvas.get_renderer()
    probe = ax.text(0, 0, "+0.00")
    text_px = probe.get_window_extent(renderer=renderer).height
    probe.remove()
    px_per_ev = abs(ax.transData.transform((0, 1))[1] - ax.transData.transform((0, 0))[1])
    text_h = text_px / px_per_ev
    fit = GAP_INSIDE_LABEL_MIN * text_h

    # A label's box carries the font's descent under the digits (GAP_BASE_LABEL_DROP of
    # its height) but nothing above them. Over a bar that descent adds to the visible
    # gap, so under a bar it is added to the pad to give the same gap.
    pad_above = ABOVE_LABEL_PAD * text_h
    pad_below = (ABOVE_LABEL_PAD + GAP_BASE_LABEL_DROP) * text_h
    for r in hatch_rows:
        for i, xi in enumerate(x):
            v = terms[r, i]
            if np.isfinite(v):
                ax.text(xi, min(v, 0.0) - pad_below, f"{v:+3.2f}",
                        color=colors[r], ha="center", va="top")

    for i, xi in enumerate(x):
        above = []
        for j in range(terms.shape[0]):
            val = terms[j, i]
            if j in hatch_rows or not np.isfinite(val):
                continue
            lo, hi = sorted((cum[j, i] - val, cum[j, i]))
            vis_lo = max(lo, 0.0)
            if hi - vis_lo >= fit:
                # box-centered on the visible part; the "+" centers with the box
                ax.text(xi, 0.5 * (vis_lo + hi) - 0.5 * text_h, f"{val:+3.2f}",
                        color="white", ha="center", va="bottom")
            else:
                above.append((val, colors[j]))
        y = max(np.nanmax(cum[:, i]), 0.0) + pad_above
        for val, c in above:
            ax.text(xi, y, f"{val:+3.2f}", color=c, ha="center", va="bottom")
            y += GAP_ABOVE_LABEL_STEP * text_h


def draw_eda_panel(fig, ax, x, eda):
    """(g): frozen, polarization and charge transfer of each stacking.

    Drawn as v1 draws its stack: FRZ, negative everywhere, starts at zero and hangs
    below it as a hatched box, and POL and CT stack from the bottom of that box, up
    through it and over it, so the top of the bar is the net interaction. No total is
    printed; (f) carries it.
    """
    terms, colors, _, hatch_rows = v1.order_gap_terms(
        eda, EDA_TERM_COLORS, EDA_TERM_NAMES, EDA_TERM_NAMES
    )
    cum = np.cumsum(np.nan_to_num(terms, nan=0.0), axis=0)

    stackplot_bar(ax, x, *terms, colors=colors, width=BARWIDTH, hatch_rows=hatch_rows)
    ax.axhline(0.0, color="k", lw=0.5, zorder=2.6)
    ax.set_ylim(*EDA_YLIM)
    ax.yaxis.set_major_locator(MultipleLocator(EDA_YTICKS[0]))
    ax.yaxis.set_minor_locator(MultipleLocator(EDA_YTICKS[1]))
    ax.set_ylabel(r"$\Delta E_{\mathrm{gap}}$ (eV)")

    label_eda_bars(fig, ax, x, terms, cum, colors, set(hatch_rows))

    eda_legend(fig, ax)


def eda_legend(fig, ax):
    """(g)'s legend: Frozen and Polarization on top, Charge Transfer under Frozen.

    The three names do not fit on one row, and a plain second column starts after the
    whole of "Charge Transfer". The column spacing is therefore made negative, by
    exactly enough to put the Polarization swatch over the start of "Transfer";
    measured from the rendered text, so it holds if a label or font changes.
    """
    order = [0, 2, 1]   # legends fill by column: [Frozen, Charge Transfer], [Polarization]
    proxies = [patches.Patch(facecolor=EDA_TERM_COLORS[k], edgecolor=EDA_TERM_COLORS[k])
               for k in order]
    names = [EDA_TERM_NAMES[k] for k in order]

    def build(colspace):
        return ax.legend(
            proxies, names,
            loc="lower left", bbox_to_anchor=(0.1, 1.03), bbox_transform=ax.transAxes,
            borderaxespad=0.0, borderpad=0.0, frameon=False,
            ncols=2, columnspacing=colspace,
        )

    leg = build(0.0)
    fig.canvas.draw()   # legend entries are only placed at draw time
    renderer = fig.canvas.get_renderer()
    ct_text = leg.get_texts()[1]
    probe = ax.text(0, 0, EDA_TERM_NAMES[2].split()[-1])     # "Transfer"
    transfer_w = probe.get_window_extent(renderer=renderer).width
    probe.remove()
    want_x = ct_text.get_window_extent(renderer=renderer).x1 - transfer_w
    have_x = leg.legend_handles[2].get_window_extent(renderer=renderer).x0
    em_px = leg.prop.get_size_in_points() * fig.dpi / 72.0
    leg.remove()
    build((want_x - have_x) / em_px)


def ratio_layout(fig):
    """Axes for ROW_LAYOUT = "ratio": (band axes, ax_f, ax_g)."""
    gs = fig.add_gridspec(
        nrows=2, ncols=4, wspace=BAND_WSPACE, hspace=GAP_HSPACE_BANDS_F, **MARGINS,
        height_ratios=[0.5, 1.2 * (1.0 + GAP_F_TO_G_RATIO)],
    )
    gaps = gs[1, :].subgridspec(2, 1, hspace=GAP_HSPACE_F_G,
                                height_ratios=[GAP_F_TO_G_RATIO, 1.0])
    ax_band = [fig.add_subplot(gs[0, 0])]
    ax_band += [fig.add_subplot(gs[0, i], sharey=ax_band[0]) for i in range(1, 4)]
    return ax_band, fig.add_subplot(gaps[0, 0]), fig.add_subplot(gaps[1, 0])


def equal_layout(fig, gap_bands_f, gap_f_g):
    """Axes for ROW_LAYOUT = "equal": three rows sized by ROW_HEIGHT_WEIGHTS, given the
    two gaps (in)."""
    W, H = fig.get_size_inches()
    x0, x1 = MARGINS["left"] * W, MARGINS["right"] * W
    top, bottom = MARGINS["top"] * H, MARGINS["bottom"] * H
    share = (top - bottom - gap_bands_f - gap_f_g) / sum(ROW_HEIGHT_WEIGHTS.values())
    if share <= 0:
        raise ValueError("figure too short for three rows plus their gaps")
    w_col = (x1 - x0) / (4 + 3 * BAND_WSPACE)

    h = {row: w * share for row, w in ROW_HEIGHT_WEIGHTS.items()}

    def rect(left, y, width, row):
        return [left / W, y / H, width / W, h[row] / H]

    y_band = top - h["bands"]
    y_f = y_band - gap_bands_f - h["f"]
    y_g = y_f - gap_f_g - h["g"]
    ax_band = [fig.add_axes(rect(x0, y_band, w_col, "bands"))]
    ax_band += [fig.add_axes(rect(x0 + i * (1 + BAND_WSPACE) * w_col, y_band, w_col, "bands"),
                             sharey=ax_band[0]) for i in range(1, 4)]
    return (ax_band, fig.add_axes(rect(x0, y_f, x1 - x0, "f")),
            fig.add_axes(rect(x0, y_g, x1 - x0, "g")))


def overhang(fig, axes):
    """(below, above): how far, in inches, the axes' labels and legends reach past the
    bottom and top of the axes themselves (worst case over `axes`)."""
    renderer = fig.canvas.get_renderer()
    H = fig.get_size_inches()[1]
    below = above = 0.0
    for ax in axes:
        pos = ax.get_position()
        tb = ax.get_tightbbox(renderer)
        below = max(below, pos.y0 * H - tb.y0 / fig.dpi)
        above = max(above, tb.y1 / fig.dpi - pos.y1 * H)
    return below, above


def build_figure(band_eda_by_stacking, kspec, gaps_in=None):
    """Draw the whole figure. `gaps_in` = (band->f, f->g) in inches selects the equal
    layout; None the ratio one."""
    fig = plt.figure(figsize=FIGSIZE_V2)
    if gaps_in is None:
        ax_band, ax_f, ax_g = ratio_layout(fig)
    else:
        ax_band, ax_f, ax_g = equal_layout(fig, *gaps_in)
    ax_band[0].set_ylabel("Energy (eV)")

    gaps_top, merged_by_stacking, band_ylim = draw_band_row(
        fig, ax_band, kspec, band_eda_by_stacking
    )
    total, eda = gap_terms(kspec, gaps_top, merged_by_stacking)

    x = np.arange(len(STACKINGS), dtype=float)
    xticklabels = [STACKING_CONFIG[s]["xtick"] for s in STACKINGS]
    for ax in (ax_f, ax_g):
        ax.set_xticks(x)
        ax.set_xticklabels(xticklabels)
        ax.set_xlim(-0.5, len(STACKINGS) - 0.5)

    # apply_common_axis_formatting sets the band row, and v1's GAP_YTICKS on (f); the two
    # gap panels then take TOTAL_YTICKS / EDA_YTICKS from the config in draw_*_panel.
    apply_common_axis_formatting(ax_band[0], ax_band, ax_f,
                                 band_ylim=band_ylim, band_yticks=BAND_YTICKS)
    draw_total_panel(ax_f, x, total, np.nansum(eda, axis=0))
    draw_eda_panel(fig, ax_g, x, eda)

    for ax, label in ((ax_f, "(f)"), (ax_g, "(g)")):
        ax.text(0, 1.03, label, ha="left", va="bottom", transform=ax.transAxes)
    if gaps_in is None:
        fig.align_ylabels([ax_band[0], ax_f, ax_g])
    else:
        align_ylabels_by_hand(fig, [ax_band[0], ax_f, ax_g])
    return fig, ax_band, ax_f, ax_g


def align_ylabels_by_hand(fig, axes):
    """fig.align_ylabels for axes made with add_axes, which it skips: it only aligns
    axes that sit in a gridspec. Every label is moved to the leftmost one's x."""
    fig.canvas.draw()
    xs = [ax.yaxis.label.get_transform().transform(ax.yaxis.label.get_position())[0]
          for ax in axes]
    x_fig = fig.transFigure.inverted().transform((min(xs), 0.0))[0]
    for ax in axes:
        ax.yaxis.set_label_coords(
            x_fig, 0.5, transform=blended_transform_factory(fig.transFigure, ax.transAxes)
        )


def main() -> None:
    setup_matplotlib_rc()
    band_eda_by_stacking = v1.load_band_eda_by_stacking()
    kspec = build_kpath_spec(v1.kpath_axis_points(band_eda_by_stacking), tol=KPATH_MATCH_ATOL)

    fig, ax_band, ax_f, ax_g = build_figure(band_eda_by_stacking, kspec)
    if ROW_LAYOUT == "equal":
        # What hangs off each row is text (tick labels, legends, panel letters), whose
        # size does not depend on the row heights, so one measuring pass is enough.
        fig.canvas.draw()
        band_below, _ = overhang(fig, ax_band)
        f_below, f_above = overhang(fig, [ax_f])
        _, g_above = overhang(fig, [ax_g])
        gaps_in = (band_below + f_above + ROW_GAP_PAD_IN,
                   f_below + g_above + ROW_GAP_PAD_IN)
        plt.close(fig)
        print(f"[INFO] equal rows: gaps {gaps_in[0]:.3f} in (bands->f), "
              f"{gaps_in[1]:.3f} in (f->g)")
        fig, *_ = build_figure(band_eda_by_stacking, kspec, gaps_in=gaps_in)
    elif ROW_LAYOUT != "ratio":
        raise ValueError("ROW_LAYOUT must be 'ratio' or 'equal'")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outpath = FIG_DIR / FIG_NAME_V2
    fig.savefig(outpath, dpi=DPI)
    fig.savefig(outpath.with_suffix(".png"), dpi=DPI)
    print(f"[INFO] wrote {outpath} and {outpath.with_suffix('.png')}")


if __name__ == "__main__":
    main()

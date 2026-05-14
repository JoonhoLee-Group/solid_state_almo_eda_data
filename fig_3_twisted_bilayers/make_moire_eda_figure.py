from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from config_moire_eda import (
    # dirs and figure
    GAP_DATA_DIR,
    MONO_DATA_DIR,
    band_data_dir,
    FIG_DIR,
    FIG_NAME,
    # systems and config
    STACKINGS,
    STACKING_CONFIG,
    BAND_SOURCE,
    GAP_PANEL_SOURCE,
    GAP_SOURCE,
    MONO_FILES,
    HOMO_IDX_FRAG0,
    HOMO_IDX_FRAG1,
    soc_correction,
    COLORS,
    COLORS_PLOT,
    FIGSIZE,
    DPI,
    KPATH_MATCH_ATOL,
)

from eda_helpers import (
    load_one_json,
    load_kpoint_series,
    get_eda_from_json,
    collect_irreducible_kpoints,
    merge_eda_dicts_along_kpath,
    get_vbm_cbm_from_merged,
)

from bandplot_helpers import (
    setup_matplotlib_rc,
    build_kpath_spec,
    plot_data_panel,
    stackplot_bar,
    annotate_gap_bars,
    make_gap_legend,
    apply_common_axis_formatting,
)


def _warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def load_band_eda_by_stacking() -> dict[str, list[dict]]:
    """Load and extract all per-kpoint band JSONs for each stacking."""

    band_eda: dict[str, list[dict]] = {}
    for stacking in STACKINGS:
        q_list = load_kpoint_series(
            band_data_dir(stacking),
            base_name=BAND_SOURCE["base_name"],
            stacking=stacking,
            k_indices=BAND_SOURCE["k_indices"],
            filename_template=BAND_SOURCE["filename_template"],
        )
        eda_dicts = [get_eda_from_json(q) for q in q_list if q.get("data")]
        band_eda[stacking] = [d for d in eda_dicts if d]
    return band_eda


def first_available_kpoints(band_eda: dict[str, list[dict]]) -> np.ndarray:
    """Use the first populated stacking as the reference for the plotted path."""

    for stacking in STACKINGS:
        kpoints = collect_irreducible_kpoints(band_eda.get(stacking, []))
        if kpoints.size:
            return kpoints
    raise ValueError("No band k-points were found in any stacking dataset.")


def compute_gaps_from_singlefile_source(kspec) -> np.ndarray:
    """
    Returns Y_cumulative shape (4, n_stackings) from the configured EDA dataset.
    Files are:
      GAP_DATA_DIR / "{base_name}_{stacking}_{suffix}.json"
    """
    gaps_list: list[list[float]] = []
    for stacking in STACKINGS:
        fname = GAP_SOURCE["filename_template"].format(
            base_name=GAP_SOURCE["base_name"],
            stacking=stacking,
            suffix=GAP_SOURCE["suffix"],
        )
        q = load_one_json(GAP_DATA_DIR, fname)
        if not q:
            gaps_list.append([np.nan, np.nan, np.nan, np.nan])
            continue

        eda = get_eda_from_json(q)
        if not eda:
            gaps_list.append([np.nan, np.nan, np.nan, np.nan])
            continue

        merged = merge_eda_dicts_along_kpath([eda], kspec.kpts, atol=KPATH_MATCH_ATOL)
        gaps = plot_data_panel(
            ax=None,
            kspec=kspec,
            eda=merged,
            homo_idx_frag0=HOMO_IDX_FRAG0,
            homo_idx_frag1=HOMO_IDX_FRAG1,
            draw=False,
        )
        gaps_list.append(gaps)

    return np.asarray(gaps_list, dtype=float).T  # (4, n_stackings)


def compute_isolated_gaps_wsoc(kspec) -> np.ndarray:
    """
    isolated_gaps_wsoc = (mos2_cbm - wse2_vbm) + soc_correction

    Monolayers are loaded from MONO_DATA_DIR and share the same absolute reference.
    """
    q_mos2 = load_one_json(MONO_DATA_DIR, MONO_FILES["MoS2"])
    q_wse2 = load_one_json(MONO_DATA_DIR, MONO_FILES["WSe2"])

    if not q_mos2 or not q_wse2:
        _warn("Missing monolayer JSON(s); strain+SOC term will be NaN.")
        return np.full(len(STACKINGS), np.nan)

    eda_mos2 = get_eda_from_json(q_mos2)
    eda_wse2 = get_eda_from_json(q_wse2)
    if not eda_mos2 or not eda_wse2:
        _warn("Empty monolayer EDA data; strain+SOC term will be NaN.")
        return np.full(len(STACKINGS), np.nan)

    mos2 = merge_eda_dicts_along_kpath([eda_mos2], kspec.kpts, atol=KPATH_MATCH_ATOL)
    wse2 = merge_eda_dicts_along_kpath([eda_wse2], kspec.kpts, atol=KPATH_MATCH_ATOL)

    mos2_vbm, mos2_cbm = get_vbm_cbm_from_merged(mos2, key="ct_orbs", homo_idx=HOMO_IDX_FRAG0)
    wse2_vbm, wse2_cbm = get_vbm_cbm_from_merged(wse2, key="ct_orbs", homo_idx=HOMO_IDX_FRAG0)

    if not np.isfinite(mos2_cbm) or not np.isfinite(wse2_vbm):
        _warn("Could not compute monolayer CBM/VBM; strain+SOC term will be NaN.")
        return np.full(len(STACKINGS), np.nan)

    isolated = mos2_cbm - wse2_vbm
    return isolated + soc_correction


def main() -> None:
    setup_matplotlib_rc()
    band_eda_by_stacking = load_band_eda_by_stacking()
    kspec = build_kpath_spec(
        first_available_kpoints(band_eda_by_stacking),
        tol=KPATH_MATCH_ATOL,
    )

    # --- Figure and layout ---
    fig = plt.figure(figsize=FIGSIZE)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=4,
        wspace=0.2,
        hspace=0.5,
        left=0.2,
        right=0.925,
        top=0.925,
        bottom=0.075,
        height_ratios=[0.5, 1.333],
    )

    ax_band = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1], sharey=fig.axes[0] if fig.axes else None),
        fig.add_subplot(gs[0, 2], sharey=fig.axes[0] if fig.axes else None),
        fig.add_subplot(gs[0, 3], sharey=fig.axes[0] if fig.axes else None),
    ]
    ax_band[0].set_ylabel("Energy (eV)")
    for ax in ax_band[1:]:
        ax.set_ylabel(None)

    # --- Top row: band panels from per-kpoint JSON series ---
    gaps_top: list[list[float]] = []

    for ax, stacking in zip(ax_band, STACKINGS):
        eda_dicts = band_eda_by_stacking[stacking]

        if not eda_dicts:
            _warn(f"No usable band JSONs for stacking '{stacking}'.")
            gaps_top.append([np.nan, np.nan, np.nan, np.nan])
        else:
            merged = merge_eda_dicts_along_kpath(eda_dicts, kspec.kpts, atol=KPATH_MATCH_ATOL)
            gaps = plot_data_panel(
                ax=ax,
                kspec=kspec,
                eda=merged,
                homo_idx_frag0=HOMO_IDX_FRAG0,
                homo_idx_frag1=HOMO_IDX_FRAG1,
                draw=True,
            )
            gaps_top.append(gaps)

        meta = STACKING_CONFIG[stacking]
        ax.text(
            0,
            1.025,
            f"{meta['panel_label']} {meta['xtick']}",
            ha="left",
            va="bottom",
            transform=ax.transAxes,
        )

    # --- Bottom row: gaps panel (can be sourced separately) ---
    axgaps = fig.add_subplot(gs[1, :])

    if GAP_PANEL_SOURCE == "band":
        # Use gaps computed from the same data as band panels
        Y_cumulative = np.asarray(gaps_top, dtype=float).T  # (4, n_stackings)
    elif GAP_PANEL_SOURCE == "gap":
        # Use the separate EDA dataset configured in GAP_SOURCE
        Y_cumulative = compute_gaps_from_singlefile_source(kspec)
    else:
        raise ValueError("GAP_PANEL_SOURCE must be 'band' or 'gap'")

    # Strain + SOC correction term
    isolated_gaps_wsoc = compute_isolated_gaps_wsoc(kspec)
    strain_corr = isolated_gaps_wsoc - Y_cumulative[0, :]

    first = Y_cumulative[0:1, :]
    rest = np.diff(Y_cumulative, axis=0)

    # gaps_terms: [strain+SOC, monolayers(frgm), frozen(frz-frgm), pol(pol-frz), ct(ct-pol)]
    gaps_terms = np.vstack([strain_corr, first, rest])
    gaps_cum = np.cumsum(gaps_terms, axis=0)

    x = np.arange(len(STACKINGS), dtype=float)
    barwidth = 2.0 / 3.0
    
    term_colors = [COLORS[4], "darkgray", COLORS[1], COLORS[2], COLORS[3]]
    stackplot_bar(
        axgaps,
        x,
        gaps_terms[0, :],
        gaps_terms[1, :],
        gaps_terms[2, :],
        gaps_terms[3, :],
        gaps_terms[4, :],
        colors=term_colors ,
        width=barwidth,
    )

    axgaps.set_xticks(x)
    axgaps.set_xticklabels([STACKING_CONFIG[s]["xtick"] for s in STACKINGS])
    axgaps.set_ylabel("Band Gap (eV)")
    axgaps.set_ylim(0.0, 1.5)
    axgaps.set_xlim(-0.5, len(STACKINGS) - 0.6)
    axgaps.text(0, 1.0588, "(g)", ha="left", va="bottom", transform=axgaps.transAxes)

    annotate_gap_bars(
        fig,
        axgaps,
        x,
        gaps_terms,
        gaps_cum,
        last_term_color="white",
        total_color="k",
        term_colors=term_colors,
    )
    make_gap_legend(axgaps)

    apply_common_axis_formatting(ax_band[0], ax_band, axgaps)
    fig.align_ylabels([ax_band[0], axgaps])

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outpath = FIG_DIR / FIG_NAME
    fig.savefig(outpath, dpi=DPI)


if __name__ == "__main__":
    main()

from __future__ import annotations

import os
import tempfile

# Keep matplotlib's TeX cache on local disk (usetex cleanup fails on NFS).
# Must run before importing matplotlib.
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(tempfile.gettempdir(), f"matplotlib-{os.getenv('USER', 'user')}"),
)

import numpy as np
import matplotlib.pyplot as plt

from config_moire_eda import (
    # dirs and figure
    GAP_DATA_DIR,
    MONO_DATA_DIR,
    MONO_LAYOUT,
    BAND_ROOT_DIR,
    BAND_LAYOUT,
    band_data_dir,
    FIG_DIR,
    FIG_NAME,
    # systems and config
    STACKINGS,
    STACKING_CONFIG,
    BAND_SOURCE,
    GAP_PANEL_SOURCE,
    GAP_SOURCE,
    EDA_OUT_DIR,
    EDA_OUT_GLOB,
    MONO_FILES,
    HOMO_IDX_FRAG0,
    HOMO_IDX_FRAG1,
    RESTRICT_TO_COMMON_KPOINTS,
    BAND_ALIGN_REF,
    DRAW_SP_BANDS,
    SP_BAND_DIR,
    SP_BAND_COLOR,
    BAND_LINEWIDTH,
    BAND_YLIM,
    BAND_YLIM_PAD,
    BAND_YTICKS,
    soc_correction,
    COLORS,
    COLORS_PLOT,
    FIGSIZE,
    DPI,
    KPATH_MATCH_ATOL,
    KPATH_ONLY_INTENDED,
    KPATH_SHIFT_FILE,
    KPATH_MESH_N,
    GAP_YLIM,
    GAP_CT_LABEL_NUDGE,
)

from eda_helpers import (
    load_one_json,
    periodic_distances,
    load_series,
    frgm_gap_from_out,
    load_kpoint_series,
    get_eda_from_json,
    collect_irreducible_kpoints,
    merge_eda_dicts_along_kpath,
    get_vbm_cbm_from_merged,
)

from bandplot_helpers import (
    setup_matplotlib_rc,
    plot_band_data,
    build_kpath_spec,
    plot_data_panel,
    phase_band_edges,
    PHASE_ORBITAL_KEYS,
    stackplot_bar,
    annotate_gap_bars,
    make_gap_legend,
    apply_common_axis_formatting,
)


def _warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def _kidx_from_name(name: str) -> int | None:
    """The trailing k index of a per-k-point JSON name, e.g. AA_MoS2WSe2_12.json -> 12."""
    try:
        return int(name.rsplit(".", 1)[0].rsplit("_", 1)[-1])
    except (ValueError, IndexError):
        return None


def _same_kpoints(a, b) -> bool:
    """True when two extracted dicts were computed on the same shifted k-mesh."""
    if not a or not b:
        return False
    fa = np.asarray([k for block in a for k in block], dtype=float)
    fb = np.asarray([k for block in b for k in block], dtype=float)
    return fa.shape == fb.shape and bool(np.allclose(fa, fb, atol=1e-8))


def ct_bands_from_ct_scan(stacking: str, pairs: list[tuple[dict, dict]]) -> list[tuple[dict, dict]]:
    """Optionally overlay "ct_orbs" from a separate CT scan in <stacking>_ct_data/.

    No-op when that directory is absent or holds no CT bands.
    """
    ct_dir = band_data_dir(f"{stacking}_ct")
    if not ct_dir.is_dir():
        return pairs

    ct_by_kidx: dict[int, dict] = {}
    for q in load_kpoint_series(
        ct_dir,
        base_name=BAND_SOURCE["base_name"],
        stacking=f"{stacking}_ct",
        k_indices=BAND_SOURCE["k_indices"],
        filename_template=BAND_SOURCE["filename_template"],
    ):
        if not q.get("data"):
            continue
        kidx = _kidx_from_name(q.get("name", ""))
        extracted = get_eda_from_json(q)
        if kidx is not None and isinstance(extracted.get("ct_orbs"), np.ndarray):
            ct_by_kidx[kidx] = extracted
    if not ct_by_kidx:
        return pairs

    out: list[tuple[dict, dict]] = []
    taken, replaced, mismatched, absent = [], [], [], []
    for q, eda in pairs:
        kidx = _kidx_from_name(q.get("name", ""))
        ct = ct_by_kidx.get(kidx) if kidx is not None else None
        had_eda_ct = isinstance(eda.get("ct_orbs"), np.ndarray)
        if ct is not None and _same_kpoints(eda.get("kpts"), ct.get("kpts")):
            eda = dict(eda)
            eda["ct_orbs"] = ct["ct_orbs"]
            taken.append(kidx)
            if had_eda_ct:
                replaced.append(kidx)
        elif had_eda_ct:
            # No usable ct file, so the eda run's own CT bands go rather than sit in a
            # panel next to bands from the other calculation.
            eda = {k: v for k, v in eda.items() if k != "ct_orbs"}
            (mismatched if ct is not None else absent).append(kidx)
        out.append((q, eda))

    if taken:
        print(f"[INFO] {stacking}: ct_orbs taken from the ct scan at "
              f"{len(taken)} k-points ({len(replaced)} replacing the eda run's)")
    if mismatched:
        _warn(f"{stacking}: ct scan k-points do not match the eda run's for kpt "
              f"{sorted(mismatched)}; eda CT bands dropped")
    if absent:
        _warn(f"{stacking}: no ct scan file for kpt {sorted(absent)}; "
              "eda CT bands dropped")
    return out


def load_band_eda_by_stacking() -> dict[str, list[dict]]:
    """Load and extract the band JSONs for each stacking.

    Two on-disk layouts, selected by BAND_LAYOUT: "series" reads the per-k-point files
    of the 771 k-path run, "single" reads one file per stacking from BAND_ROOT_DIR.
    """

    band_eda: dict[str, list[dict]] = {}
    for stacking in STACKINGS:
        if BAND_LAYOUT == "single":
            fname = GAP_SOURCE["filename_template"].format(
                base_name=GAP_SOURCE["base_name"],
                stacking=stacking,
                suffix=GAP_SOURCE["suffix"],
            )
            q = load_one_json(BAND_ROOT_DIR, fname)
            q_list = [q] if q else []
        elif BAND_LAYOUT == "series":
            q_list = load_kpoint_series(
                band_data_dir(stacking),
                base_name=BAND_SOURCE["base_name"],
                stacking=stacking,
                k_indices=BAND_SOURCE["k_indices"],
                filename_template=BAND_SOURCE["filename_template"],
            )
        else:
            raise ValueError(f"BAND_LAYOUT must be 'single' or 'series', got {BAND_LAYOUT!r}")

        pairs = [(q, get_eda_from_json(q)) for q in q_list if q.get("data")]
        if BAND_LAYOUT == "series":
            pairs = ct_bands_from_ct_scan(stacking, pairs)
        band_eda[stacking] = [d for _, d in pairs if d]
    return band_eda


def intended_kpoints() -> np.ndarray | None:
    """The fractional k-points the scan was designed around, or None if not restricting.

    k_path_full.txt holds kpts_shift values in units of 1/N for mp_mesh = [N,N,1], so dividing
    by N gives the fractional coordinate each job was aimed at.
    """
    if not KPATH_ONLY_INTENDED:
        return None
    if not KPATH_SHIFT_FILE.is_file():
        _warn(f"{KPATH_SHIFT_FILE} not found; using every k-point that lies on the path.")
        return None
    shifts = np.atleast_2d(np.loadtxt(KPATH_SHIFT_FILE))
    return shifts / float(KPATH_MESH_N)


def restrict_to_intended(source_kpoints: np.ndarray) -> np.ndarray:
    """Drop incidental mesh points, keeping only those the scan aimed at."""
    intended = intended_kpoints()
    if intended is None or source_kpoints.size == 0:
        return source_kpoints
    keep = [p for p in source_kpoints
            if periodic_distances(intended, p).min() <= KPATH_MATCH_ATOL]
    if not keep:
        _warn("No source k-point matched the intended list; keeping all of them.")
        return source_kpoints
    return np.asarray(keep, dtype=float)


def kpath_axis_points(band_eda: dict[str, list[dict]]) -> np.ndarray:
    """The k-points the path axis is built from.

    Use the intended k-list so every stacking shares one axis; missing points show as gaps.
    """
    intended = intended_kpoints()
    if intended is not None and len(intended):
        return intended
    return first_available_kpoints(band_eda)


def first_available_kpoints(band_eda: dict[str, list[dict]]) -> np.ndarray:
    """Use the first populated stacking as the reference for the plotted path."""

    for stacking in STACKINGS:
        kpoints = restrict_to_intended(collect_irreducible_kpoints(band_eda.get(stacking, [])))
        if kpoints.size:
            return kpoints
    raise ValueError("No band k-points were found in any stacking dataset.")


def compute_gaps_from_singlefile_source(kspec) -> np.ndarray:
    """Returns (4, n_stackings) cumulative gaps from GAP_SOURCE files."""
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

        # Fallback for datasets without fragmo orbital energies: read the Frgm gap from
        # the .out file.
        if not np.isfinite(gaps[0]):
            gaps[0] = frgm_gap_from_out(
                EDA_OUT_DIR,
                EDA_OUT_GLOB.format(
                    base_name=GAP_SOURCE["base_name"], stacking=stacking
                ),
            )

        gaps_list.append(gaps)

    return np.asarray(gaps_list, dtype=float).T  # (4, n_stackings)


def compute_isolated_gaps_wsoc(kspec, row_masks: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """
    isolated_gaps_wsoc = (mos2_cbm - wse2_vbm) + soc_correction

    Monolayers are loaded from MONO_DATA_DIR and share the same absolute reference.

    row_masks restricts each stacking to its own sampled rows so the subtraction is
    like-for-like.
    """
    def load_mono(name: str) -> list[dict]:
        """Monolayer EDA dicts, from a k-point series or a single file."""
        if MONO_LAYOUT == "series":
            qs = load_series(MONO_DATA_DIR / f"{name}_data", f"{name}_")
        else:
            q = load_one_json(MONO_DATA_DIR, name)
            qs = [q] if q else []
        return [d for d in (get_eda_from_json(q) for q in qs if q.get("data")) if d]

    eda_mos2 = load_mono(MONO_FILES["MoS2"])
    eda_wse2 = load_mono(MONO_FILES["WSe2"])
    if not eda_mos2 or not eda_wse2:
        _warn("Missing or empty monolayer data; strain+SOC term will be NaN.")
        return np.full(len(STACKINGS), np.nan)

    mos2 = merge_eda_dicts_along_kpath(eda_mos2, kspec.kpts, atol=KPATH_MATCH_ATOL)
    wse2 = merge_eda_dicts_along_kpath(eda_wse2, kspec.kpts, atol=KPATH_MATCH_ATOL)

    mos2_cb = mos2["ct_orbs"][:, HOMO_IDX_FRAG0 + 1]
    wse2_vb = wse2["ct_orbs"][:, HOMO_IDX_FRAG1]

    isolated = np.empty(len(STACKINGS), dtype=float)
    for i, stacking in enumerate(STACKINGS):
        mask = None if row_masks is None else row_masks.get(stacking)
        cb = mos2_cb if mask is None else mos2_cb[mask]
        vb = wse2_vb if mask is None else wse2_vb[mask]
        with np.errstate(invalid="ignore"):
            cbm = np.nanmin(cb) if np.any(~np.isnan(cb)) else np.nan
            vbm = np.nanmax(vb) if np.any(~np.isnan(vb)) else np.nan
        isolated[i] = cbm - vbm

    if not np.all(np.isfinite(isolated)):
        _warn("Could not compute monolayer CBM/VBM for every stacking; "
              "strain+SOC will be NaN there.")

    return isolated + soc_correction


def load_sp_bands(kspec) -> dict[str, np.ndarray]:
    """The unstrained sp monolayers, merged onto the plotted k-path.

    Returned under 'sp_orbs_0' / 'sp_orbs_1' to match the fragment ordering (0 = MoS2,
    1 = WSe2). These are a separate single-point calculation rather than part of the EDA,
    which is what makes them usable as an external zero: the strain shift then shows up
    directly as the offset of the frgm bands below it.
    """
    out: dict[str, np.ndarray] = {}
    for idx, key in ((0, "MoS2"), (1, "WSe2")):
        name = MONO_FILES[key]
        qs = load_series(SP_BAND_DIR / f"{name}_data", f"{name}_")
        eds = [d for d in (get_eda_from_json(q) for q in qs if q.get("data")) if d]
        if not eds:
            _warn(f"No sp monolayer data for {key} in {SP_BAND_DIR}/{name}_data/")
            continue
        merged = merge_eda_dicts_along_kpath(eds, kspec.kpts, atol=KPATH_MATCH_ATOL)
        if isinstance(merged.get("ct_orbs"), np.ndarray):
            out[f"sp_orbs_{idx}"] = merged["ct_orbs"]
    return out


def kpoint_coverage(merged_by_stacking: dict[str, dict]) -> np.ndarray | None:
    """Report per-stacking k-point coverage; return the rows common to all of them.

    Returns None when every stacking already covers the same rows.
    """
    filled = {}
    for stacking, merged in merged_by_stacking.items():
        key = next((k for k in merged if "orbs" in k), None)
        if key is None:
            continue
        filled[stacking] = ~np.isnan(merged[key][:, 0])

    if not filled:
        return None

    counts = {s: int(m.sum()) for s, m in filled.items()}
    if len(set(counts.values())) == 1:
        return None

    common = np.logical_and.reduce(list(filled.values()))
    scope = ("the gap panel is NOT a like-for-like comparison"
             if GAP_PANEL_SOURCE == "band"
             else "the drawn band curves cover different parts of the path")
    _warn(
        "stackings do not cover the same k-points: "
        + ", ".join(f"{s}={n}" for s, n in counts.items())
        + f" (common to all: {int(common.sum())}). Band edges are taken with "
          f"nanmax/nanmin, which skip missing rows, so {scope}. Finish the k-path scan, "
          "or set RESTRICT_TO_COMMON_KPOINTS = True."
    )
    return common


def restrict_to_rows(merged: dict, keep: np.ndarray) -> dict:
    """Blank out every orbital row outside `keep`, so the edges use one common grid."""
    out = dict(merged)
    for key, val in merged.items():
        if "orbs" in key and isinstance(val, np.ndarray) and val.ndim == 2:
            masked = val.copy()
            masked[~keep, :] = np.nan
            out[key] = masked
    return out


def order_gap_terms(gaps_terms, term_colors, legend_labels, term_names):
    """Drop terms with no data and move the ones that are negative to the bottom.

    A term that is NaN for every stacking has not been calculated anywhere -- Strain+SOC
    without both sp monolayers -- and a NaN at the bottom of a stacked bar takes every
    segment above it with it, so it is dropped rather than drawn.

    A term that is negative wherever it is finite is drawn first, so the bar starts at
    that value and hangs below zero. The segments above it then stack from there and the
    top of the bar is still the total. Its row index is returned so the caller can draw
    it as a hatched overlay and label it below the axis zero.

    A term that is negative for some stackings and positive for others is left where it
    is: no single ordering puts it at the bottom of every bar, and moving it for some
    would make the bars mean different things.
    """
    keep, negative = [], []
    for i, row in enumerate(np.asarray(gaps_terms, dtype=float)):
        finite = row[np.isfinite(row)]
        if finite.size == 0:
            _warn(f"gap term '{term_names[i]}' has no data for any stacking; dropped")
            continue
        keep.append(i)
        if (finite <= 0).all():
            negative.append(i)
        elif (finite < 0).any():
            _warn(f"gap term '{term_names[i]}' changes sign across stackings; left in "
                  "place rather than hung below zero")

    order = negative + [i for i in keep if i not in negative]
    kept_names = {term_names[i] for i in order}
    return (
        np.asarray(gaps_terms, dtype=float)[order],
        [term_colors[i] for i in order],
        [label for label in legend_labels if label in kept_names],
        set(range(len(negative))),
    )


def main() -> None:
    setup_matplotlib_rc()
    band_eda_by_stacking = load_band_eda_by_stacking()
    kspec = build_kpath_spec(
        kpath_axis_points(band_eda_by_stacking),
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

    sp_bands = load_sp_bands(kspec) if (DRAW_SP_BANDS or BAND_ALIGN_REF == "sp") else {}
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
    common_rows = kpoint_coverage(merged_by_stacking)
    if common_rows is not None and RESTRICT_TO_COMMON_KPOINTS:
        print(f"[INFO] restricting all stackings to the {int(common_rows.sum())} shared k-points")
        merged_by_stacking = {s: restrict_to_rows(m, common_rows)
                              for s, m in merged_by_stacking.items()}

    band_lo, band_hi = np.inf, -np.inf   # HOMO/LUMO envelope, in reference-shifted eV
    ref_phase_used = None

    for ax, stacking in zip(ax_band, STACKINGS):
        eda_dicts = band_eda_by_stacking[stacking]

        if not eda_dicts:
            _warn(f"No usable band JSONs for stacking '{stacking}'.")
            gaps_top.append([np.nan, np.nan, np.nan, np.nan])
        else:
            merged = merged_by_stacking[stacking]

            # One reference for every phase of this stacking, so the phases are drawn on
            # a common scale instead of each being pinned at its own VBM.
            edges = phase_band_edges(
                merged,
                homo_idx_frag0=HOMO_IDX_FRAG0,
                homo_idx_frag1=HOMO_IDX_FRAG1,
            )
            energy_ref = None
            if BAND_ALIGN_REF == "sp":
                if np.isfinite(sp_vbm):
                    energy_ref = sp_vbm
                    ref_phase_used = "sp"
                else:
                    _warn("No sp monolayer bands to reference against; leaving unshifted.")
                    energy_ref = 0.0
                    ref_phase_used = "raw (no shift)"
            elif BAND_ALIGN_REF == "raw":
                energy_ref = 0.0
                ref_phase_used = "raw (no shift)"
            elif BAND_ALIGN_REF is not None and edges:
                phase = BAND_ALIGN_REF
                if phase not in edges:
                    phase = next(p for p in PHASE_ORBITAL_KEYS if p in edges)
                    _warn(
                        f"{stacking}: no '{BAND_ALIGN_REF}' bands to reference against; "
                        f"using '{phase}' instead."
                    )
                energy_ref = edges[phase]["vbm"]
                ref_phase_used = phase

            for e in edges.values():
                # each phase sits at its own VBM when there is no common reference
                shift = e["vbm"] if energy_ref is None else energy_ref
                band_lo = min(band_lo, e["lo"] - shift)
                band_hi = max(band_hi, e["hi"] - shift)

            # With a common reference the sp bands take it too; with per-phase
            # referencing they are pinned at their own VBM like every other phase.
            sp_shift = sp_vbm if energy_ref is None else energy_ref
            if DRAW_SP_BANDS and np.isfinite(sp_shift):
                for key, h, ls, marker in (("sp_orbs_0", HOMO_IDX_FRAG0, "-", "v"),
                                           ("sp_orbs_1", HOMO_IDX_FRAG1, "--", "o")):
                    arr = sp_bands.get(key)
                    if arr is None:
                        continue
                    plot_band_data(
                        ax, kspec, arr - sp_shift, color=SP_BAND_COLOR,
                        homo_idx=h, lt_gap=BAND_LINEWIDTH, marker=marker, ls=ls,
                    )
                    with np.errstate(invalid="ignore"):
                        band_lo = min(band_lo, float(np.nanmin(arr[:, h])) - sp_shift)
                        band_hi = max(band_hi, float(np.nanmax(arr[:, h + 1])) - sp_shift)

            gaps = plot_data_panel(
                ax=ax,
                kspec=kspec,
                eda=merged,
                homo_idx_frag0=HOMO_IDX_FRAG0,
                homo_idx_frag1=HOMO_IDX_FRAG1,
                draw=True,
                energy_ref=energy_ref,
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
        Y_cumulative = np.asarray(gaps_top, dtype=float).T  # (4, n_stackings)
    elif GAP_PANEL_SOURCE == "gap":
        Y_cumulative = compute_gaps_from_singlefile_source(kspec)
    else:
        raise ValueError("GAP_PANEL_SOURCE must be 'band' or 'gap'")

    # Evaluate the monolayer reference on each stacking's own k-points, so the
    # subtraction that forms Strain+SOC is like-for-like.
    row_masks = {}
    for stacking, merged in merged_by_stacking.items():
        key = next((k for k in merged if "orbs" in k), None)
        if key is not None:
            row_masks[stacking] = ~np.isnan(merged[key][:, 0])
    # Masking only makes sense when the monolayers are sampled on the same path as the
    # stackings. A single kmesh file populates just the handful of path rows its mesh
    # happens to hit, and intersecting that with a stacking's rows can leave nothing.
    isolated_gaps_wsoc = compute_isolated_gaps_wsoc(
        kspec, row_masks=row_masks if MONO_LAYOUT == "series" else None
    )

    # The isolated-fragment (frgm) gap is the base of the stack. If it is missing,
    # Strain+SOC and Monolayers are left out (not drawn as NaN) and the stack starts
    # at Frozen.
    frgm_available = bool(np.isfinite(Y_cumulative[0, :]).any())

    term_names = ["Strain+SOC", "Monolayers", "Frozen", "Polarization", "Charge Transfer"]

    if frgm_available:
        strain_corr = isolated_gaps_wsoc - Y_cumulative[0, :]
        # [strain+SOC, monolayers(frgm), frozen(frz-frgm), pol(pol-frz), ct(ct-pol)]
        gaps_terms = np.vstack([strain_corr, Y_cumulative[0:1, :], np.diff(Y_cumulative, axis=0)])
        term_colors = [COLORS[4], *COLORS_PLOT]
        legend_labels = ["Monolayers", "Frozen", "Strain+SOC"]
    else:
        _warn(
            "No isolated-fragment orbital energies (fragmo.*.orbital_energies) in the "
            "band data; dropping the Strain+SOC and Monolayers segments. Re-run with "
            "'scf_print_frgm = true' to restore them."
        )
        # [frozen, pol(pol-frz), ct(ct-pol)]
        gaps_terms = np.vstack([Y_cumulative[1:2, :], np.diff(Y_cumulative[1:, :], axis=0)])
        term_colors = list(COLORS_PLOT[1:])
        legend_labels = ["Frozen"]
        term_names = term_names[2:]

    gaps_terms, term_colors, legend_labels, hatch_rows = order_gap_terms(
        gaps_terms, term_colors, legend_labels, term_names
    )

    # A term that has not been calculated for a stacking adds no height, so the bar ends
    # at whatever the gap is after the last stage that run has reached. Rewinding the
    # cumulative across a below-zero row puts the label of the section above it at the
    # zero line, rather than inside the box where the box's own label already is.
    gaps_cum = np.cumsum(np.nan_to_num(gaps_terms, nan=0.0), axis=0)
    for row in hatch_rows:
        gaps_cum[row] -= np.nan_to_num(gaps_terms[row], nan=0.0)

    x = np.arange(len(STACKINGS), dtype=float)
    barwidth = 2.0 / 3.0

    stackplot_bar(
        axgaps,
        x,
        *gaps_terms,
        colors=term_colors,
        width=barwidth,
        hatch_rows=hatch_rows,
    )

    axgaps.set_xticks(x)
    axgaps.set_xticklabels([STACKING_CONFIG[s]["xtick"] for s in STACKINGS])
    axgaps.set_ylabel("Band Gap (eV)")
    axgaps.set_ylim(*GAP_YLIM)
    axgaps.set_xlim(-0.5, len(STACKINGS) - 0.6)
    axgaps.text(0, 1.0588, "(f)", ha="left", va="bottom", transform=axgaps.transAxes)

    annotate_gap_bars(
        fig,
        axgaps,
        x,
        gaps_terms,
        gaps_cum,
        last_term_color="white",
        total_color="k",
        term_colors=term_colors,
        below_zero_rows=hatch_rows,
        last_term_nudge=GAP_CT_LABEL_NUDGE,
    )
    make_gap_legend(axgaps, legend_labels)

    if BAND_YLIM is not None:
        band_ylim = tuple(BAND_YLIM)
        print(f"[INFO] band panel ylim {band_ylim[0]:.2f} .. {band_ylim[1]:.2f} eV (set in config)")
    elif np.isfinite(band_lo) and np.isfinite(band_hi) and band_hi > band_lo:
        pad = BAND_YLIM_PAD
        band_ylim = (band_lo - pad, band_hi + pad)
        ref_note = ("no shift, raw orbital energies" if BAND_ALIGN_REF == "raw"
                    else f"{ref_phase_used} VBM = 0")
        print(f"[INFO] band panel ylim {band_ylim[0]:.2f} .. {band_ylim[1]:.2f} eV "
              f"({ref_note})")
    else:
        band_ylim = None

    apply_common_axis_formatting(
        ax_band[0], ax_band, axgaps, band_ylim=band_ylim, band_yticks=BAND_YTICKS
    )
    fig.align_ylabels([ax_band[0], axgaps])

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outpath = FIG_DIR / FIG_NAME
    fig.savefig(outpath, dpi=DPI)
    # A PNG beside the PDF, so the figure can be looked at without converting it first.
    fig.savefig(outpath.with_suffix(".png"), dpi=DPI)
    print(f"[INFO] wrote {outpath} and {outpath.with_suffix('.png')}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path
import numpy as np

# ----------------------------
# I/O
# ----------------------------
GAP_DATA_DIR = Path("version_2/qcpbc_771_kmesh/grid_sg_1_solv/json_data/")
KPATH_RUN_DIR = Path("version_2/qcpbc_771_kpath/")
BAND_ROOT_DIR = KPATH_RUN_DIR / "json_data"

# Bands live in per-stacking subfolders like:
#   version_2/qcpbc_771_kpath/json_data/AA_data/
def band_data_dir(stacking: str) -> Path:
    return BAND_ROOT_DIR / f"{stacking}_data"

MONO_DATA_DIR = Path("version_2/qcpbc_771_kmesh/grid_sg_1_solv/json_data/")
MONO_LAYOUT = "single"   # "series" (per-k-point files) or "single"

FIG_DIR = Path(".")
FIG_NAME = "figure_3_twisted_bilayers.pdf"

# ----------------------------
# K-path
# ----------------------------
KPATH_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.5, 0.0, 0.0),
        (1.0 / 3.0, 1.0 / 3.0, 0.0),
        (0.0, 0.0, 0.0),
    ],
    dtype=float,
)
PATH_LABELS = [r"$\Gamma$", "$M$", "$K$", r"$\Gamma$"]
KPATH_MATCH_ATOL = 2e-3

KPATH_ONLY_INTENDED = True
KPATH_SHIFT_FILE = KPATH_RUN_DIR / "k_path_full.txt"
KPATH_MESH_N = 7   # mp_mesh = [N,N,1]; kpts_shift is in units of 1/N

# ----------------------------
# Systems and ordering (fixed)
# ----------------------------
STACKINGS = ["AA", "ABSe", "BR", "ABW"]

STACKING_CONFIG = {
    "AA":   {"panel_label": "(b)", "xtick": r"$AA$"},
    "ABSe": {"panel_label": "(c)", "xtick": r"$AB_\mathrm{Se}$"},
    "BR":   {"panel_label": "(d)", "xtick": "BR"},
    "ABW":  {"panel_label": "(e)", "xtick": r"$AB_\mathrm{W}$"},
}

# ----------------------------
# Data sources
# ----------------------------
# Top-row band panels (per-kpoint files):
#   version_2/qcpbc_771_kpath/json_data/AA_data/AA_MoS2WSe2_0.json
BAND_SOURCE = {
    "base_name": "MoS2WSe2",
    "k_indices": None,  # None => auto-scan numeric suffix files and sort
    "filename_template": "{stacking}_{base_name}_{kidx}.json",
}

# How the band-panel data is laid out on disk:
#   "single" : one file per stacking in BAND_ROOT_DIR holding every k-point, named by
#              GAP_SOURCE
#   "series" : one file per k-point under BAND_ROOT_DIR/<stacking>_data/, named by
#              BAND_SOURCE
BAND_LAYOUT = "series"

# Bottom-row gap panel source selection:
#   - "band": use gaps from the same data as the top band panels
#   - "gap":  use the separate EDA dataset files below
# "band" reads the k-path files the band panels use; "gap" reads the k-mesh EDA files in
# GAP_DATA_DIR.
GAP_PANEL_SOURCE = "band"  # "band" or "gap"

# Bottom-row gap dataset files:
#   version_2/qcpbc_771_kmesh/grid_sg_1_solv/json_data/MoS2WSe2_AA_eda.json
GAP_SOURCE = {
    "base_name": "MoS2WSe2",
    "suffix": "eda",
    "filename_template": "{base_name}_{stacking}_{suffix}.json",
}

# Fallback source for the isolated-fragment gap (the "PBC Frgm" rows of the .out) if a
# JSON lacks fragmo energies.
EDA_OUT_DIR = Path("version_2/qcpbc_771_kmesh/grid_sg_1_solv")
EDA_OUT_GLOB = "{base_name}_{stacking}_eda_*.out"

# Monolayers (for isolated gap + strain+SOC correction)
MONO_FILES = {
    "MoS2": "MoS2_sp",
    "WSe2": "WSe2_sp",
}

# ----------------------------
# Indices (fixed)
# ----------------------------
# Index of the highest occupied band, 0-based, per fragment. The solv runs are GTH
# pseudopotentials + MOLOPT basis, so both fragments carry 13 valence electrons per
# k-point ("Alpha electrons per fragment: 13, 13" in the .out header) and the HOMO is at
# index 12 for each. The supersystem index is derived downstream as
# HOMO_IDX_FRAG0 + HOMO_IDX_FRAG1 + 1.
HOMO_IDX_FRAG0 = 12   # MoS2
HOMO_IDX_FRAG1 = 12   # WSe2

# ----------------------------
# k-point coverage
# ----------------------------
# Missing k-points are filled with NaN and the band edges are taken with nanmax/nanmin,
# which skip them silently. If the stackings do not all cover the same k-points, their
# gaps are computed over different subsets of the path and panel (g) compares numbers
# that are not on the same footing.
# True  : restrict every stacking to the k-points all of them have, so the comparison is
#         internally consistent.
# False : use whatever each stacking has, and warn when they differ.
RESTRICT_TO_COMMON_KPOINTS = True

# ----------------------------
# Band-panel energy reference
# ----------------------------
# "sp"   : put the unstrained sp monolayers' VBM at 0. They are a separate calculation
#          from the EDA, so this is the one reference that is external to it; the strain
#          shift then shows up directly as the offset of the frgm bands below zero.
# "raw"  : no shift at all. Orbital energies are plotted as they come out of the
#          calculation (converted to eV), so every phase sits at its own absolute
#          energy and nothing is referenced to anything.
# None   : pin every EDA phase at its own VBM. Each phase's valence edge is drawn at 0,
#          so the phases cannot be compared to each other -- only their gaps can.
# "frgm" | "frz" | "pol" | "ct":
#          put that phase's VBM at 0 and shift every other phase by the SAME amount, so
#          the bands move between phases and the level shifts are visible. Falls back to
#          the first available phase if the named one is missing from the data.
# In every case the two fragments within a phase share a reference, which is what
# preserves the type-II offset between the layers.
BAND_ALIGN_REF = "frgm"

# Band-panel y-limits (eV). Set to None to derive them from the HOMO/LUMO envelope
# instead, in which case BAND_YLIM_PAD is the margin added around it.
BAND_YLIM = (-1, 1.5)
BAND_YLIM_PAD = 0

# Band-panel y tick spacing (eV). Set to None to scale with the axis range.
BAND_YTICKS = (0.5, 0.25)   # (major, minor)

# Which bands to draw, as offsets from each fragment's HOMO index:
#   0 = HOMO, 1 = LUMO, 2 = LUMO+1, -1 = HOMO-1, ...
# Bands beyond what a dataset contains are skipped with a warning.
BAND_OFFSETS = (-3,-2,-1,0,1,2,3)

# Band-curve styling. Markers are off by default; set BAND_MARKERSIZE > 0 to show the
# individual sampled k-points.
BAND_LINEWIDTH = 1
BAND_MARKERSIZE = 0.0

# Optionally overlay unstrained sp monolayer bands on the band panels, from per-k-point
# files under SP_BAND_DIR. Off here; BAND_ALIGN_REF = "sp" needs them loaded either way.
DRAW_SP_BANDS = False
# Unused unless DRAW_SP_BANDS or BAND_ALIGN_REF = "sp"; no sp k-path data is included
# in this repo.
SP_BAND_DIR = Path("version_2/qcpbc_771_kpath/json_data")
SP_BAND_COLOR = "k"

# ----------------------------
# Gap panel
# ----------------------------
# y range of panel (g). The frozen term is negative in the solv run, so the stack hangs
# below zero and the axis has to hold the overlay box and the label row under it.
GAP_YLIM = (-0.2, 1.35)

# A term that is negative for every stacking is drawn first, so the bar starts at that
# value, and the sub-zero part is marked with an unfilled hatched box in the term's own
# color -- the same overlay convention as figure 2, so "removed by this term" reads the
# same way in both. GAP_NEG_HATCH_LW is the width the stroke ends up at: it is drawn at
# twice this and clipped to its own box, since matplotlib centers an edge on the outline
# and half of it would otherwise sit outside the bar.
GAP_NEG_HATCH = "////"
GAP_NEG_HATCH_LW = 0.75 * 1.35
# The connectors between bars are drawn at half alpha, which tints a hatch against
# whatever is behind it instead of lightening it. They take the solid equivalent of that
# tone instead, so the hatch is one color the whole way across.
GAP_CONNECTOR_ALPHA = 0.5

# y tick spacing of panel (g): (major, minor).
GAP_YTICKS = (0.1, 0.05)

# make_moire_eda_figure_v2.py splits the gap panel in two, and its panels take their
# ranges and ticks from here instead of GAP_YLIM / GAP_YTICKS (make_moire_eda_figure.py
# uses those; v2 applies GAP_YTICKS too, then overrides them).
# (f): one bar per stacking, the total band gap.
TOTAL_YLIM = (0.0, 1.5)
TOTAL_YTICKS = (0.5, 0.25)    # (major, minor)
# (g): the frozen, polarization and charge-transfer terms.
EDA_YLIM = (-0.21, 0.22)
EDA_YTICKS = (0.1, 0.05)      # (major, minor)

# Drop the last term's in-bar label by this fraction of a label height. It is there for
# a charge-transfer section only as tall as its own label, where the label would
# otherwise hang over the top edge; at 0 the label sits just inside the bottom edge,
# which is what keeps it clear of the polarization label below it.
GAP_CT_LABEL_NUDGE = 0.0

# Spacing of the stacked labels above a bar, and of the total above them, in label
# heights. One per gap, so trimming it buys back a few percent of the axis under a tall
# stack -- which is what stops the total running into the top spine.
GAP_ABOVE_LABEL_STEP = 1.0

# Gap between the deepest below-zero box and the row of labels under it, in eV. Raising
# the row any further would put it inside the boxes.
GAP_NEG_LABEL_PAD = 0.0

# Clearance kept between two labels drawn inside the same bar, in label heights. A
# section shorter than its own label overflows it, so without this the label of the
# section above would be written into the overflow.
GAP_LABEL_MIN_GAP = 0.08

# The lowest section's label is set from the axis zero, and a label's box carries the
# font's descent below its digits. Dropping it by this fraction of a label height puts
# the digits themselves on the line rather than floating above it.
GAP_BASE_LABEL_DROP = 0.12

# A label centered on a section too short to hold it overflows both edges, and the
# label of the section above starts right at that overflow. Dropping it by this
# fraction of a label height opens the gap between the two.
GAP_SHORT_LABEL_DROP = 0.08

# Minimum section height (in label heights) to hold its label inside; label boxes
# include ascent/descent, so values < 1 work. See _inside_label_spans in bandplot_helpers.
GAP_INSIDE_LABEL_MIN = 0.85

# ----------------------------
# Corrections (fixed)
# ----------------------------
# One per stacking, in STACKINGS order. QCPBC is scalar-relativistic, so the shift SOC
# produces in the type-II gap is added here from the QE pair in fig_s2_bilayer_soc:
# 03_data/QE_scf_soc (SOC on) against 03_data/QE_scf_fixed (off), per stacking. Being a
# difference between two QE runs it corrects for the missing physics rather than
# importing an absolute level. Negative because SOC raises the upper branch of
# the split WSe2 valence edge and closes the gap -- roughly half the ~0.45 eV K-point
# valence splitting of WSe2.
soc_correction = np.asarray([-0.225, -0.223, -0.223, -0.223])

# ----------------------------
# Plot styling (fixed)
# ----------------------------
COLORS = ["#662D91", "#00ADDC", "#F15A22", "#FDB913", "#00A651"]
# Per EDA phase, in the order they are drawn: frgm, frz, pol, ct. Both rows of the
# figure take their phase colors from here, so a band curve and the gap segment it
# belongs to cannot drift apart. Frozen is the purple figure 2 gives Pauli
# repulsion, which is the frozen term's dominant component.
COLORS_PLOT = ["darkgray", COLORS[0], COLORS[2], COLORS[3]]

FIGSIZE = (3.5, 3.75)
DPI = 300
FONT_SIZE = 10

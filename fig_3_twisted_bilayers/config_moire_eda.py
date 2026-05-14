from __future__ import annotations

from pathlib import Path
import numpy as np

# ----------------------------
# I/O
# ----------------------------
GAP_DATA_DIR = Path("03_data/771_json_data")
BAND_ROOT_DIR = Path("03_data/551_json_data")

# Bands live in per-stacking subfolders like:
#   03_data/551_json_data/AA_data/
def band_data_dir(stacking: str) -> Path:
    return BAND_ROOT_DIR / f"{stacking}_data"

MONO_DATA_DIR = GAP_DATA_DIR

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

# ----------------------------
# Systems and ordering (fixed)
# ----------------------------
STACKINGS = ["AA", "ABSe", "BR", "ABW"]

STACKING_CONFIG = {
    "AA":   {"panel_label": "(c)", "xtick": r"$AA$"},
    "ABSe": {"panel_label": "(d)", "xtick": r"$AB_\mathrm{Se}$"},
    "BR":   {"panel_label": "(e)", "xtick": "BR"},
    "ABW":  {"panel_label": "(f)", "xtick": r"$AB_\mathrm{W}$"},
}

# ----------------------------
# Data sources
# ----------------------------
# Top-row band panels (per-kpoint files):
#   03_data/551_json_data/AA_data/AA_MoS2WSe2_0.json
BAND_SOURCE = {
    "base_name": "MoS2WSe2",
    "k_indices": None,  # None => auto-scan numeric suffix files and sort
    "filename_template": "{stacking}_{base_name}_{kidx}.json",
}

# Bottom-row gap panel source selection:
#   - "band": use gaps from the same data as the top band panels
#   - "gap":  use the separate EDA dataset files below
GAP_PANEL_SOURCE = "gap"  # "band" or "gap"

# Bottom-row gap dataset files:
#   03_data/771_json_data/MoS2WSe2_AA_eda_771.json
GAP_SOURCE = {
    "base_name": "MoS2WSe2",
    "suffix": "eda_771",
    "filename_template": "{base_name}_{stacking}_{suffix}.json",
}

# Monolayers (for isolated gap + strain+SOC correction)
MONO_FILES = {
    "MoS2": "MoS2WSe2_MoS2_sp_771",
    "WSe2": "MoS2WSe2_WSe2_sp_771",
}

# ----------------------------
# Indices (fixed)
# ----------------------------
HOMO_IDX_FRAG0 = 12
HOMO_IDX_FRAG1 = 12

# ----------------------------
# Corrections (fixed)
# ----------------------------
soc_correction = np.asarray([-0.225, -0.223, -0.223, -0.223])

# ----------------------------
# Plot styling (fixed)
# ----------------------------
COLORS = ["#662D91", "#00ADDC", "#F15A22", "#FDB913", "#00A651"]
COLORS_PLOT = ["darkgray", COLORS[1], COLORS[2], COLORS[3]]

FIGSIZE = (3.5, 3.75)
DPI = 300
FONT_SIZE = 10

"""Figure 2: periodic ALMO-EDA of molecular crystals with the dimer EDA overlaid.

Nothing in this script writes to, or reads through, the calculation outputs;
the extracted_data.txt files and the figures it emits are the only I/O.
"""

import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib import rc
from matplotlib.colors import to_rgb, to_hex
from matplotlib.path import Path as MplPath
import matplotlib.patheffects as patheffects

from scipy.constants import physical_constants, N_A, calorie, kilo

# =============================================================================
# ============================= USER DECISIONS ================================
# Everything below this banner and above the "END USER DECISIONS" banner is a
# choice, not a result. Nothing further down the file needs editing to change
# the appearance, the normalization, or where a correction is charged.
# =============================================================================

# -----------------------------------------------------------------------------
# 1. DATA SOURCES
# -----------------------------------------------------------------------------
# Both files are hand-extracted transcriptions of the printed EDA blocks, in
# kJ/mol, per unit cell (periodic) or per dimer (molecular).
#
#   periodic  : QCPBC, B97M-V-D4/def2-TZVP, 3x3x3 mp_mesh, eda_frz_decomp true,
#               eda_bsse true, eda_absse true. The exception is CCDC 1541529,
#               whose EDA ran without eda_bsse / eda_absse and whose BSSE and
#               ABSSE come from a separate jobtype = bsse run,
#               *_bsse_*.out (see section 3b). Blocks "Frozen Decomposition"
#               and "Basic EDA Quantities" of revision_qcpbc/*/*.out. The file
#               carries both the orthogonal decomposition (ORTHO_ELEC,
#               ORTHO_PAULI, DISP) and the classical one (CLS_ELEC, MOD_PAULI,
#               CLS_DISP); only the orthogonal one is read. The two sum to the
#               same frozen energy, so which one is read does not change any
#               total, only how the frozen energy is divided into components.
#   molecular : Q-Chem, B97M-V-D4/def2-TZVP dimer EDA2 (eda_bsse FALSE), blocks
#               "Frozen Decomposition" and "Basic EDA Quantities" of
#               revision_qchem/*/*_dimer_eda.out. ELEC / PAULI / DISP there are
#               the orthogonal decomposition, so they are the direct
#               counterparts of ORTHO_ELEC / ORTHO_PAULI / DISP above.
#               BSSE_CP_ON and BSSE_CP_OFF are the counterpoise-corrected and
#               uncorrected interaction energies of the second (jobtype BSSE)
#               job in the same *_dimer_eda.in / .out, after the @@@
#               separator. That job uses D3S(BJ) rather than D4 because D4
#               cannot handle ghost atoms. An empirical dispersion
#               correction cannot contribute to the BSSE in any case, so the
#               difference of the two is unaffected by the substitution.
PERIODIC_DATA_FILE  = "revision_qcpbc/extracted_data.txt"
MOLECULAR_DATA_FILE = "revision_qchem/extracted_data.txt"

# -----------------------------------------------------------------------------
# 2. NORMALIZATION  (all plotted numbers are kcal/mol per fragment)
# -----------------------------------------------------------------------------
# The periodic EDA is per unit cell and must be divided by the number of
# fragments (molecules) in the cell. These counts are the number of fragment
# blocks in the input echo of revision_qcpbc/<id>/*.out (ccdc_1541529 has no
# .in), and equal the number of rows in the final "Counterpoise Correction"
# block of the .out that prints one. A system present
# in the data file but absent here is a hard error, not a guess.
N_FRAGMENTS_PERIODIC = {
    "1101021": 4,   # aspirin form I
    "1541529": 8,   # aspirin form IV
    "1821703": 4,   # aspirin / theophylline cocrystal   (2 + 2)
    "1877787": 4,   # aspirin / carbamazepine cocrystal  (2 + 2)
}
# The molecular EDA is per dimer, i.e. per 2 fragments, for every system.
N_FRAGMENTS_MOLECULAR = 2

# -----------------------------------------------------------------------------
# 3. CORRECTION ROUTING
# -----------------------------------------------------------------------------
# Neither correction is printed as a number of its own, so each is derived from
# keys that are printed, then charged to one plotted component.
#
# (a) Periodic: FRZ_ABSSE = FROZEN - (ORTHO_ELEC + ORTHO_PAULI + DISP), charged
#     to Pauli repulsion. The three orthogonal components are the whole of the
#     frozen energy apart from the ABSSE correction, so their shortfall against
#     the printed FROZEN is that correction. It is already inside FROZEN and so
#     inside TOTAL, which means charging it only moves it between sections and
#     leaves every total unchanged. It comes out at ~-1 kJ/mol per cell, i.e.
#     ~-0.06 kcal/mol per fragment, so it makes the plotted Pauli repulsion
#     slightly less positive. Deriving it from the CLS_* triple instead would
#     give the same number to within 1e-4 kJ/mol, since the two triples sum to
#     the same frozen energy.
# (b) Molecular: BSSE = BSSE_CP_ON - BSSE_CP_OFF, charged to charge transfer.
#     The dimer EDA2 job ran with EDA_BSSE FALSE, so its printed E_vct / E_int
#     carry no counterpoise correction; charging the BSSE to charge transfer
#     matches the periodic convention, where E_vct is printed "(Counterpoise +
#     ABSSE correction)". The difference is positive (destabilizing, ~+3 kJ/mol
#     per dimer), so it makes the molecular charge transfer less negative and
#     the plotted molecular total is the counterpoise-corrected interaction
#     energy. It is NOT inside the printed molecular TOTAL, which is why that
#     file is loaded with total_includes_corrections=False.
#
# Each entry declares the keys its derivation reads. Those keys must be present
# in the data file -- an absent one is a hard error, which is what catches a
# renamed or mistyped key -- but any of them may be null, in which case the
# correction cannot be formed and the target component is plotted uncorrected,
# with a warning naming the system and the correction.
PERIODIC_CORRECTIONS = {
    "FRZ_ABSSE": {
        "component": "Pauli Repulsion",
        "requires":  ("FROZEN", "ORTHO_ELEC", "ORTHO_PAULI", "DISP"),
        "derive":    lambda raw: raw["FROZEN"] - (raw["ORTHO_ELEC"]
                                                  + raw["ORTHO_PAULI"]
                                                  + raw["DISP"]),
    },
}
MOLECULAR_CORRECTIONS = {
    "BSSE": {
        "component": "Charge Transfer",
        "requires":  ("BSSE_CP_ON", "BSSE_CP_OFF"),
        "derive":    lambda raw: raw["BSSE_CP_ON"] - raw["BSSE_CP_OFF"],
    },
}

# -----------------------------------------------------------------------------
# 3b. MANUALLY APPLIED BSSE / ABSSE  (periodic, per system)
# -----------------------------------------------------------------------------
# A system whose EDA did not apply its own counterpoise / ABSSE corrections
# carries the BSSE and ABSSE printed by a separate jobtype = bsse run as keys
# of its own; their presence means its E_frz and E_vct are bare, and they are
# added by apply_manual_bsse_absse, whose docstring has the signs. The keys
# are optional per system but come as a pair (one alone is a hard error), and
# a null pair is warned about and skipped, as in section 3.
MANUAL_BSSE_KEY  = "BSSE"
MANUAL_ABSSE_KEY = "ABSSE"
# Where each half is charged. The frozen half goes to the same component as the
# derived FRZ_ABSSE of section 3, so a bar does not change meaning depending on
# which route supplied the correction.
MANUAL_BSSE_FROZEN_COMPONENTS = ("Pauli Repulsion", "Frozen")
MANUAL_BSSE_CT_COMPONENT      = "Charge Transfer"

# -----------------------------------------------------------------------------
# 4. COMPONENTS, STACKING ORDER, COLORS
# -----------------------------------------------------------------------------
# Dict order is the stacking order: positive sections are stacked upward from
# zero in this order, then negative sections are stacked downward from the top
# of the positive stack in this order. The legend order is set separately by
# LEGEND_ORDER, so changing one does not change the other.
PERIODIC_COMPONENT_KEYS = {
    "Pauli Repulsion": "ORTHO_PAULI",
    "Electrostatics":  "ORTHO_ELEC",
    "Dispersion":      "DISP",
    "Polarization":    "POLARIZATION",
    "Charge Transfer": "CHARGE TRANSFER",
}
# The molecular file names the same orthogonal quantities without the prefix,
# so the two dicts share their component names but not their data-file keys.
MOLECULAR_COMPONENT_KEYS = {
    "Pauli Repulsion": "PAULI",
    "Electrostatics":  "ELEC",
    "Dispersion":      "DISP",
    "Polarization":    "POLARIZATION",
    "Charge Transfer": "CHARGE TRANSFER",
}

colors = ["#662D91", "#00ADDC", "#F15A22", "#FDB913", "#00A651"]
colors_map = {
    "Electrostatics":  colors[4],   # green
    "Pauli Repulsion": colors[0],   # purple
    "Dispersion":      colors[1],   # blue
    "Polarization":    colors[2],   # orange
    "Charge Transfer": colors[3],   # yellow
}
LEGEND_ORDER = ["Electrostatics", "Pauli Repulsion", "Dispersion",
                "Polarization", "Charge Transfer"]
# Legend text, if it should differ from the internal component name.
LEGEND_LABELS = {
    "Electrostatics":  "Electrostatics",
    "Pauli Repulsion": "Pauli Repulsion",
    "Dispersion":      "Dispersion",
    "Polarization":    "Polarization",
    "Charge Transfer": "Charge Transfer",
}
# Labels drawn on a colored fill pick black or white from its luminance; these
# win over that choice. Labels drawn outside a bar use the component color.
LABEL_TEXT_COLOR_OVERRIDES = {"Charge Transfer": "white"}
OVERLAY_LIGHTEN_AMOUNT = 0.55   # overlay edge color = fill mixed with white

# -----------------------------------------------------------------------------
# 5. OVERLAY ANCHORING
# -----------------------------------------------------------------------------
# Which edge of a solid section the hatched molecular overlay is aligned to.
# "top" for both signs means every overlay hangs from the top edge downward, so
# the exposed (un-hatched) solid is always the bottom of the section.
OVERLAY_ANCHOR_EDGE = {"positive": "top", "negative": "top"}

# -----------------------------------------------------------------------------
# 6. LABEL PLACEMENT  (main figure: percentage + periodic value)
# -----------------------------------------------------------------------------
# Every component carries two numbers, and a short section cannot hold both, so
# one of them is pushed out into the left gutter. Which one is a fixed choice,
# not a per-label decision: the gutter holds kcal/mol values and nothing else,
# so its contents are identified by position alone.
#
# Per component, with H = the hatched overlay region, E = the exposed solid
# below it, and S = the whole section (H + E):
#   * the percentage stays inside the section, in the first region of
#     PERCENT_REGION_PREFERENCE that holds it;
#   * the periodic value is centered in E when the percentage took H and E still
#     holds the value; otherwise it goes to the gutter, left of the bar and
#     centered on S -- unless S spans zero, in which case it is centered between
#     zero and the section's most negative edge, keeping it off the zero
#     gridline.
# "Fits" means the region is at least LABEL_FIT_PADDING times the label's
# rendered height tall, measured in data units after the layout is final. The
# measurement is of the actual string and includes the halo/box margin, so a
# label that fits cannot bleed its halo into the neighboring section. The last
# entry of PERCENT_REGION_PREFERENCE is a last resort and is tested without the
# padding factor.
LABEL_FIT_PADDING = 1.25
# Regions the percentage will accept, best first. With only "hatch", the
# percentage always sits on the hatch, even if it overhangs. Add "solid" /
# "section" to allow falling back into the solid.
PERCENT_REGION_PREFERENCE = ["hatch"]
# Where the percentage sits:
#   "center" : centered on the hatched overlay
#   "top"    : hangs down from the section's top edge, so it never reaches the
#              component stacked above it
#   "bottom" : rises from the section's bottom edge, so it never reaches the
#              component stacked below it
# The edges are the section's, not the overlay's.
#
# The negative stack runs Electrostatics, Dispersion, Polarization, Charge
# Transfer downward, so "above" and "below" mean that order.
PERCENT_LABEL_ANCHOR = {
    "Pauli Repulsion": "center",
    "Electrostatics":  "center",
    "Dispersion":      "top",       # keeps the halo out of Electrostatics
    "Polarization":    "bottom",    # keeps the halo out of Charge Transfer; it
                                    # reaches up into Dispersion instead
    "Charge Transfer": "top",       # keeps the halo out of Polarization
}
# Points of gap beyond the halo, top anchor (measured from the text-box top).
PERCENT_LABEL_EDGE_CLEARANCE = 1.0
# Points of gap beyond the halo, bottom anchor (measured from the baseline).
# The room is the exposed solid under the overlay, and the halo takes part of
# it; going higher needs a thinner IN_BAR_LABEL_HALO_LINEWIDTH or a smaller
# FONT_SIZE. The console warns when this has eaten the margin to the overlay.
PERCENT_LABEL_BOTTOM_CLEARANCE = 1.0
VALUE_TO_GUTTER_WHEN_NO_ROOM = True        # False: force the value into S instead
GUTTER_LABEL_PAD_X = 1.0 / 60.0            # in units of `width`, left of the bar
# A gutter label sits in open space, where it can land on a major gridline. When
# True it is nudged vertically by the smallest amount that clears every
# gridline. This is best effort: it happens before the gutter is packed, and
# packing may put a label back on a line. The halo keeps a number legible over a
# gridline, so clearing one is a preference; not overlapping another label is
# not, and that is the constraint packing enforces. Labels inside a bar are
# never moved.
AVOID_GRIDLINE_COLLISIONS = True
GRIDLINE_CLEARANCE = 0.20                  # fraction of a text height
# Clear space between two gutter labels, on top of their half heights, as a
# fraction of the mean of those heights. Unlike the gridline clearance this is
# a hard constraint: the labels in a gutter are packed to respect it exactly.
GUTTER_LABEL_MIN_GAP = 0.15
# Legibility of a label drawn on top of a hatched region. The halo/box color is
# always the component's own solid fill, so the treatment is invisible where a
# label sits on solid color and only does work where it sits on hatching.
#   "plain" : no treatment
#   "halo"  : text outlined in the fill color (thin, keeps the hatch visible)
#   "box"   : text on a small rounded patch of the fill color (hides the hatch
#             under the number entirely)
# Labels drawn inside a bar are aligned on their first digit, so a column of
# numbers lines up vertically whatever their signs and widths -- the 5 of "58%"
# sits directly above the 3 of "+34.0". The sign hangs to the left of that
# alignment line. The block of labels in a column is centered on the bar.
# False centers each label individually. Gutter labels are unaffected; they
# stay right-aligned against the bar.
ALIGN_IN_BAR_LABELS = True
IN_BAR_LABEL_STYLE = "halo"
IN_BAR_LABEL_HALO_LINEWIDTH = 2.5      # points
IN_BAR_LABEL_BOX_PAD = 0.18            # in units of the font size
VALUE_LABEL_FMT = "${:+3.1f}$"
PERCENT_LABEL_FMT = "${:.0f}\\%$"
# Manual per-system nudges, if a label still lands badly:
#   LABEL_OVERRIDES["1821703"]["Polarization"]["value"] = {"y": -12.0}
# Accepted keys inside "value" / "percent": x, y, ha, va, color.
LABEL_OVERRIDES = {}

# -----------------------------------------------------------------------------
# 7. SHAPE / STYLE
# -----------------------------------------------------------------------------
USE_TEX = True
FONT_SIZE = 10
FIGSIZE = (6. + 3./4., 3. + 1./2.)      # inches
width = 1.25                            # x spacing per system; bars are width/3
# Pauli reaches ~+85 kcal/mol per fragment; bars span about [-36, +86].
ylim = (-50, 90)                        # kcal/mol per fragment
# Wide major spacing leaves gutter labels room to clear gridlines.
Y_MAJOR_TICK = 30
Y_MINOR_TICK = 10
ylabel = "Cohesive Energy (kcal/mol)"
LEGEND_NCOL = 3
expand_ylim_for_overlay = False         # True: widen ylim so no overlay clips
TOTAL_LABEL_OFFSET = 2.5                # kcal/mol below the bar bottom
overlay_hatch = "//"
overlay_linewidth = 1.35
# Matplotlib centers a patch edge on its outline, so half of it spills into the
# neighboring section. When True the overlay is stroked at twice this width and
# clipped to its own rectangle, leaving exactly overlay_linewidth points visible
# and all of it inside the rectangle. The hatched area still encodes |molecular
# value| exactly; only the stroke moves.
OVERLAY_STROKE_INSIDE = True

# Which systems are drawn, and their x tick labels. False means "in the lookup
# but not plotted"; a system in the data but not in this lookup is an error.
CCDC_ID_lookup = {"BENZENE"   : ("Benzene", False),
                  "1101021"   : ("Aspirin I", True),
                  "1541529"   : ("Aspirin IV", True),
                  "1821703"   : ("Aspirin\nTheophylline", True),
                  "1877787"   : ("Aspirin\nCarbamazepine", True)}
# Left to right order of the panels.
PLOT_ORDER = ["1101021", "1541529", "1821703", "1877787"]

# -----------------------------------------------------------------------------
# 8. OUTPUT
# -----------------------------------------------------------------------------
# Label modes, all with identical geometry. main() renders only
# periodic_values (the main figure); the others are available modes.
#   periodic_values  : periodic energy + molecular/periodic percentage (main)
#   molecular_values : molecular energy, centered in the hatched region
#   molecular_percent: percentage only, centered in the hatched region
OUTPUT_STEMS = {
    "periodic_values":   "figure_2_molecular_crystals",
    "molecular_values":  "figure_2_molecular_crystals_molecular_values",
    "molecular_percent": "figure_2_molecular_crystals_molecular_percent",
}
SAVE_PDF = True
SAVE_PNG = True
PNG_DPI = 300

# Tolerance for the internal consistency checks against the printed totals,
# in kJ/mol. The extracted values are transcribed to 4 decimals, so the sum of
# six of them is good to ~1e-3; anything above this is a transcription error.
TOTAL_CHECK_ATOL_KJMOL = 0.01

# =============================================================================
# =========================== END USER DECISIONS ==============================
# =============================================================================

E_h, _unit, _rel_unc = physical_constants["Hartree energy"]
J_per_kcal = calorie * kilo
hartree_to_kcalmol = E_h * N_A / J_per_kcal
kJmol_to_kcalmol = 1000.0 / J_per_kcal

rc('text', usetex=USE_TEX)
rc('font', family='serif')  # LaTeX default is Computer Modern
plt.rcParams['font.size'] = FONT_SIZE


def lighten_color(color, amount=OVERLAY_LIGHTEN_AMOUNT):
    """Return a lighter hex color by mixing color with white.

    amount = 0 leaves the color unchanged; amount = 1 returns white.
    This does not use alpha/transparency.
    """
    r, g, b = to_rgb(color)
    return to_hex((
        r + (1.0 - r) * amount,
        g + (1.0 - g) * amount,
        b + (1.0 - b) * amount,
    ))


colors_map_light = {name: lighten_color(color) for name, color in colors_map.items()}


def readable_text_color(fill_color):
    """Choose black or white text for a solid fill color."""
    r, g, b = to_rgb(fill_color)
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "black" if luminance > 0.55 else "white"


def component_label_color(contribution_name):
    """Color for a label drawn on top of a component's fill."""
    if contribution_name in LABEL_TEXT_COLOR_OVERRIDES:
        return LABEL_TEXT_COLOR_OVERRIDES[contribution_name]
    return readable_text_color(colors_map[contribution_name])


# -----------------------------------------------------------------------------
# Loading. Every failure here is raised, never warned past: a figure built from
# silently dropped or silently duplicated components is worse than no figure.
# -----------------------------------------------------------------------------

def _read_eda_json(filepath):
    """Parse an extracted_data.txt.

    The files are strict JSON, so this is json.load with one hook. A value that
    is absent or null parses to None; the caller
    drops that component rather than guessing at a value for it.

    The hook rejects duplicate keys, which json otherwise collapses to the last
    occurrence -- silently mislabeling a system instead of failing.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        try:
            return json.load(f, object_pairs_hook=_reject_duplicate_keys)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{filepath} is not parseable as JSON: {exc}") from exc


def _reject_duplicate_keys(pairs):
    keys = [key for key, _value in pairs]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(
            f"duplicate keys {duplicates} in the extracted data. json.load would "
            "silently keep the last one, so the systems would be mislabeled. Fix "
            "the data file."
        )
    return dict(pairs)


# -----------------------------------------------------------------------------
# A component whose value is absent or null is carried as None all the way from
# the data file to the drawing code, so there is exactly one representation of
# it and no sentinel value that could be mistaken for an energy. These
# three helpers are what every consumer of that None goes through.
# -----------------------------------------------------------------------------

def _sum_or_none(values):
    """Sum values, or return None if any one of them is missing.

    A sum over a subset of the components is not a total, so it is never
    returned as one.
    """
    values = list(values)
    if any(value is None for value in values):
        return None
    return sum(values)


def _number_or_dash(value, fmt="{:+10.3f}"):
    """Format a value, or "--" if it is absent or null."""
    return "--" if value is None else fmt.format(value)


def _percent_or_dash(periodic_value, molecular_value):
    """Format |molecular| / |periodic| * 100, or "--" if either is missing."""
    if periodic_value is None or molecular_value is None:
        return "--"
    if np.isclose(periodic_value, 0.0, atol=1e-12):
        return "--"
    return "{:.1f}%".format(100.0 * abs(molecular_value) / abs(periodic_value))


# =============================================================================
# ================= MANUAL BSSE / ABSSE -- see section 3b =====================
# Everything this correction does is in this one function and in the two blocks
# in load_extracted_eda_data marked with the same banner.
# =============================================================================

def apply_manual_bsse_absse(raw_components, components_kjmol, label, raw_id_key):
    """Add BSSE and ABSSE to the frozen term and to charge transfer by hand.

    A system that carries neither key had its EDA job apply both corrections
    itself; this is a no-op for it. A system that carries both is one whose EDA
    job did not, so its printed E_frz is the bare frozen energy and its printed
    E_vct the bare charge transfer, and the two numbers of the separate
    jobtype = bsse run are folded in here instead.

    The signs are those the bsse run states for its own output:

        BSSE  = sum_A [E_A - E_A(gh)] >= 0, with E_int(CP) = E_int + BSSE.
        ABSSE = sum_A [E_A(aux) - E_A], which moves the isolated-fragment
                reference of the frozen term from sum_A E_A to sum_A E_A(aux).

    so the corrected frozen energy is E_frz - ABSSE, and, since the whole of
    the counterpoise correction is charged to the last EDA step, the corrected
    charge transfer is E_vct + BSSE + ABSSE. Those are exactly the two labels a
    self-correcting job prints, "(-ABSSE correction)" and "(Counterpoise +
    ABSSE correction)". The two ABSSE halves cancel, so the net effect on the
    total is +BSSE, i.e. the plotted total becomes the counterpoise-corrected
    interaction energy.

    components_kjmol is modified in place, as the section 3 corrections do.

    Returns
    -------
    dict : correction name -> kJ/mol actually applied, empty if the system
    carries no BSSE/ABSSE pair or the pair could not be used.
    """
    present = [key for key in (MANUAL_BSSE_KEY, MANUAL_ABSSE_KEY)
               if key in raw_components]
    if not present:
        return {}
    if len(present) == 1:
        missing = (MANUAL_ABSSE_KEY if present[0] == MANUAL_BSSE_KEY
                   else MANUAL_BSSE_KEY)
        raise KeyError(
            f"{label}: {raw_id_key} carries {present[0]} but not {missing}. The "
            "two are a pair -- together they mean the printed frozen term and "
            "charge transfer are uncorrected. Add the missing one, or remove "
            "both if the EDA job applied its own corrections."
        )

    unavailable = sorted(key for key in present if raw_components[key] is None)
    if unavailable:
        verb = "is" if len(unavailable) == 1 else "are"
        print(f"Warning: {label} {raw_id_key} cannot apply its manual "
              f"BSSE/ABSSE because {unavailable} {verb} null; its frozen term "
              "and charge transfer are plotted uncorrected.")
        return {}

    bsse = float(raw_components[MANUAL_BSSE_KEY])
    absse = float(raw_components[MANUAL_ABSSE_KEY])
    applied = {
        "MANUAL_FRZ_ABSSE": -absse,
        "MANUAL_CT_BSSE":   bsse + absse,
    }
    frozen_component = next((name for name in MANUAL_BSSE_FROZEN_COMPONENTS
                             if name in components_kjmol), None)
    if frozen_component is None:
        raise KeyError(
            f"{label}: none of {list(MANUAL_BSSE_FROZEN_COMPONENTS)} is a "
            f"plotted component, so the frozen half of {raw_id_key}'s ABSSE has "
            "nowhere to go. Add the component that carries the frozen energy to "
            "MANUAL_BSSE_FROZEN_COMPONENTS."
        )
    targets = {
        "MANUAL_FRZ_ABSSE": frozen_component,
        "MANUAL_CT_BSSE":   MANUAL_BSSE_CT_COMPONENT,
    }
    for name, value in applied.items():
        target = targets[name]
        if target not in components_kjmol:
            raise KeyError(
                f"{label}: the manual {name} is routed to {target!r}, which is "
                "not a plotted component."
            )
        if components_kjmol[target] is not None:
            components_kjmol[target] += value

    print(f"Note: {label} {raw_id_key} carries {MANUAL_BSSE_KEY} and "
          f"{MANUAL_ABSSE_KEY}, so they are taken to be absent from its printed "
          f"frozen term and charge transfer and are added here: "
          f"{frozen_component} {applied['MANUAL_FRZ_ABSSE']:+.4f}, "
          f"{MANUAL_BSSE_CT_COMPONENT} {applied['MANUAL_CT_BSSE']:+.4f} kJ/mol.")
    return applied

# =============================================================================
# ======================= END MANUAL BSSE / ABSSE =============================
# =============================================================================


def load_extracted_eda_data(filepath, component_keys, corrections,
                            n_fragments, total_key="TOTAL",
                            total_includes_corrections=True, label=""):
    """Load one extracted_data.txt and return kcal/mol per fragment.

    Parameters
    ----------
    component_keys : dict
        plotted component name -> key in the data file. Every one of those keys
        must be present for every system; a key whose value is null yields
        None for that component, which the drawing code drops from the bar.
    corrections : dict
        derived correction name -> {"component", "requires", "derive"}; see
        CORRECTION ROUTING. Every key in "requires" must be present. If any of
        them is null the correction cannot be formed, which is warned about and
        its target component is plotted uncorrected.
    n_fragments : dict or int
        per-system fragment count, or one count for all systems.
    total_includes_corrections : bool
        True if the printed total already contains the derived corrections
        (periodic E_int), False if it does not (molecular E_int, which was
        computed with EDA_BSSE FALSE).

    Returns
    -------
    dict : system id -> {component name: kcal/mol per fragment, or None if it
    is absent or null}, in the order given by component_keys.
    """
    raw_data = _read_eda_json(filepath)

    eda_by_id = {}
    for raw_id_key, raw_components in raw_data.items():
        id_key = raw_id_key.replace("CCDC_", "").replace("CCDC", "")

        if isinstance(n_fragments, dict):
            if id_key not in n_fragments:
                raise KeyError(
                    f"{label}: no fragment count for {raw_id_key} in the user "
                    "decisions block. Add it rather than assuming a value; the "
                    "per-fragment normalization depends on it."
                )
            nfrgm = n_fragments[id_key]
        else:
            nfrgm = n_fragments

        # A key that is not in the file at all is a structural error -- a
        # rename, or a typo in this script -- and is never read as a blank
        # value. Only a key that is present with no value counts as missing
        # data, so "absent" cannot be confused with "misspelled".
        required = list(component_keys.values()) + [total_key]
        for correction in corrections.values():
            required += list(correction["requires"])
        absent = [key for key in dict.fromkeys(required)
                  if key not in raw_components]
        if absent:
            raise KeyError(f"{label}: {raw_id_key} is missing {absent}")

        components_kjmol = {}
        for name, key in component_keys.items():
            raw_value = raw_components[key]
            components_kjmol[name] = (None if raw_value is None
                                      else float(raw_value))
        blank = [name for name, value in components_kjmol.items()
                 if value is None]
        if blank:
            print(f"Warning: {label} {raw_id_key} has null for {blank}; "
                  "those components are dropped from its bar, and it gets no "
                  "total label. Fill them in to plot the complete system.")

        sum_before_corrections = _sum_or_none(components_kjmol.values())

        applied = {}
        for correction_name, correction in corrections.items():
            target = correction["component"]
            if target not in components_kjmol:
                raise KeyError(
                    f"{label}: correction {correction_name} is routed to "
                    f"{target!r}, which is not a plotted component."
                )
            inputs = {key: raw_components[key] for key in correction["requires"]}
            unavailable = sorted(key for key, value in inputs.items()
                                 if value is None)
            if unavailable:
                verb = "is" if len(unavailable) == 1 else "are"
                print(f"Warning: {label} {raw_id_key} cannot form "
                      f"{correction_name} because {unavailable} {verb} null; "
                      f"{target} is plotted without it.")
                continue
            value = float(correction["derive"](
                {key: float(raw) for key, raw in inputs.items()}))
            applied[correction_name] = value
            if components_kjmol[target] is not None:
                components_kjmol[target] += value

        # ===== MANUAL BSSE / ABSSE: see section 3b =====
        manual_applied = apply_manual_bsse_absse(raw_components,
                                                 components_kjmol,
                                                 label, raw_id_key)
        # ===== END MANUAL BSSE / ABSSE =====

        sum_after_corrections = _sum_or_none(components_kjmol.values())

        # Consistency with the printed total, when there is a complete set of
        # numbers to check it against. A system with a null component has
        # nothing to check, which is reported rather than passed over quietly.
        printed_total = raw_components[total_key]
        reference_sum = (sum_after_corrections if total_includes_corrections
                         else sum_before_corrections)
        # ===== MANUAL BSSE / ABSSE: a system only carries the pair because
        # its printed total does not contain it either, so it comes back out
        # of the check whatever total_includes_corrections says. =====
        if manual_applied and reference_sum is not None:
            reference_sum -= sum(manual_applied.values())
        if printed_total is None:
            skip_reason = f"no {total_key} in the data file"
        elif reference_sum is None:
            skip_reason = "one or more components are null"
        elif len(applied) != len(corrections):
            skip_reason = "a correction could not be formed"
        else:
            skip_reason = None

        if skip_reason is not None:
            print(f"Note: {label} {raw_id_key} total check skipped "
                  f"({skip_reason}).")
        else:
            printed_total = float(printed_total)
            if not np.isclose(reference_sum, printed_total,
                              atol=TOTAL_CHECK_ATOL_KJMOL, rtol=0.0):
                raise ValueError(
                    f"{label}: {raw_id_key} components sum to {reference_sum:.4f} "
                    f"kJ/mol but {total_key} is {printed_total:.4f} kJ/mol "
                    f"(corrections {'included in' if total_includes_corrections else 'excluded from'} "
                    "the printed total). Check the transcription."
                )

        eda_by_id[id_key] = {
            name: (None if value is None else value * kJmol_to_kcalmol / nfrgm)
            for name, value in components_kjmol.items()
        }

        printed_str = _number_or_dash(
            None if raw_components[total_key] is None
            else float(raw_components[total_key]), "{:10.4f}")
        total_str = _number_or_dash(
            None if sum_after_corrections is None
            else sum_after_corrections * kJmol_to_kcalmol / nfrgm, "{:+8.3f}")
        derived_str = ", ".join("{} = {:+.4f}".format(name, value)
                                for name, value
                                in {**applied, **manual_applied}.items()) or "none"
        print(f"{label:9s} {raw_id_key:14s} nfrgm = {nfrgm}, "
              f"printed {total_key} = {printed_str:>10s} kJ/mol, "
              f"derived [{derived_str}] kJ/mol, "
              f"plotted total = {total_str:>9s} kcal/mol per fragment")

    return eda_by_id


ORTHOGONAL_COMPONENTS_NOTE = ("the orthogonal frozen decomposition (ORTHO_ELEC,",
                              "ORTHO_PAULI, DISP), not the classical one.")
CLASSICAL_COMPONENTS_NOTE = ("the classical frozen decomposition (CLS_ELEC,",
                             "MOD_PAULI, CLS_DISP), not the orthogonal one.")


def print_component_table(periodic_eda, molecular_eda,
                          components_note=ORTHOGONAL_COMPONENTS_NOTE):
    """Print every plotted number with its convention stated next to it.

    components_note names the frozen decomposition actually plotted, as a pair
    of lines.
    """
    print("")
    print("Plotted values, kcal/mol per fragment (molecule).")
    print(f"  components: {components_note[0]}")
    print(f"              {components_note[1]}")
    print("  periodic  : QCPBC B97M-V-D4/def2-TZVP, E_int per unit cell / n_fragments,")
    print("              derived FRZ_ABSSE folded into Pauli Repulsion.")
    print("  molecular : Q-Chem B97M-V-D4/def2-TZVP dimer EDA2, per dimer / 2,")
    print("              derived BSSE folded into Charge Transfer.")
    print("  percent   : |molecular| / |periodic| * 100.")
    print("  --        : not transcribed yet; dropped from the figure.")
    print("")
    header = f"{'system':22s} {'component':18s} {'periodic':>10s} {'molecular':>10s} {'percent':>8s}"
    print(header)
    print("-" * len(header))
    for id_key in PLOT_ORDER:
        title = CCDC_ID_lookup[id_key][0].replace("\n", " ")
        periodic_components = periodic_eda[id_key]
        molecular_components = molecular_eda.get(id_key, {})
        for name, periodic_value in periodic_components.items():
            molecular_value = molecular_components.get(name)
            print(f"{title:22s} {name:18s} "
                  f"{_number_or_dash(periodic_value):>10s} "
                  f"{_number_or_dash(molecular_value):>10s} "
                  f"{_percent_or_dash(periodic_value, molecular_value):>8s}")
        periodic_total = _sum_or_none(periodic_components.values())
        molecular_total = (_sum_or_none(molecular_components.values())
                           if molecular_components else None)
        print(f"{title:22s} {'TOTAL':18s} "
              f"{_number_or_dash(periodic_total):>10s} "
              f"{_number_or_dash(molecular_total):>10s} "
              f"{_percent_or_dash(periodic_total, molecular_total):>8s}")
        print("-" * len(header))


# -----------------------------------------------------------------------------
# Geometry of one bar group.
# -----------------------------------------------------------------------------

def get_component_bar_segments(eda_data, plot_index=None):
    """Return y extents for each solid component section.

    Positive sections are stacked upward from zero in dict order, then negative
    sections are stacked downward from the top of the positive stack, also in
    dict order. Positive and negative sections sit on two adjacent x positions.

    A component with no value has no section, and is absent from the result
    rather than present with zero height: the stack closes up over it, so the
    bar is the sum of what is known and never implies that the missing term is
    small. Callers test membership to find out whether a section exists.

    The stacking matches plot_component_stack.
    """
    segments = {}
    current_baseline = 0.0

    for contribution_name, energy_val in eda_data.items():
        if energy_val is None or energy_val < 0:
            continue

        y0 = current_baseline
        y1 = current_baseline + energy_val
        segments[contribution_name] = {
            "x": None if plot_index is None else plot_index - 2 * width / 3,
            "y0": y0,
            "y1": y1,
            "lower": min(y0, y1),
            "upper": max(y0, y1),
            "original_value": energy_val,
        }
        current_baseline = y1

    for contribution_name, energy_val in eda_data.items():
        if energy_val is None or energy_val >= 0:
            continue

        y0 = current_baseline
        y1 = current_baseline + energy_val
        segments[contribution_name] = {
            "x": None if plot_index is None else plot_index - width / 3,
            "y0": y0,
            "y1": y1,
            "lower": min(y0, y1),
            "upper": max(y0, y1),
            "original_value": energy_val,
        }
        current_baseline = y1

    return segments


def get_overlay_extent(segment, molecular_value):
    """Return (bottom, top) of the hatched overlay inside a solid section.

    Single source of truth for the anchoring: both the drawing and the label
    placement call this, so they cannot disagree about where the hatch is.
    """
    sign_key = "positive" if segment["original_value"] >= 0 else "negative"
    edge = OVERLAY_ANCHOR_EDGE[sign_key]
    height = abs(molecular_value)

    if edge == "top":
        return segment["upper"] - height, segment["upper"]
    if edge == "bottom":
        return segment["lower"], segment["lower"] + height
    raise ValueError(
        f"OVERLAY_ANCHOR_EDGE[{sign_key!r}] is {edge!r}; expected 'top' or 'bottom'."
    )


def get_exposed_extent(segment, molecular_value):
    """Return (bottom, top) of the un-hatched part of a solid section.

    Empty (bottom == top) if the molecular magnitude covers the whole section.
    """
    overlay_bottom, overlay_top = get_overlay_extent(segment, molecular_value)
    sign_key = "positive" if segment["original_value"] >= 0 else "negative"

    if OVERLAY_ANCHOR_EDGE[sign_key] == "top":
        bottom, top = segment["lower"], overlay_bottom
    else:
        bottom, top = overlay_top, segment["upper"]

    if top < bottom:      # |molecular| > |periodic|; nothing is exposed
        return bottom, bottom
    return bottom, top


def get_stacked_bar_bounds(eda_data):
    """Return min/max y coordinates produced by the stacked-bar logic."""
    segments = get_component_bar_segments(eda_data)
    bounds = [0.0]
    for segment in segments.values():
        bounds.extend([segment["lower"], segment["upper"]])
    return min(bounds), max(bounds)


def get_overlay_bounds(eda_data, overlay_eda_i):
    """Return y bounds spanned by the hatched overlays."""
    segments = get_component_bar_segments(eda_data)
    bounds = []
    for contribution_name, overlay_val in overlay_eda_i.items():
        if contribution_name not in segments:
            continue
        bounds.extend(get_overlay_extent(segments[contribution_name], overlay_val))
    if not bounds:
        return 0.0, 0.0
    return min(bounds), max(bounds)


def rounded_ylim(ymins, ymaxs, major_tick=Y_MAJOR_TICK, pad=1.0):
    """Round y limits out to the nearest major tick after adding padding."""
    ymin = major_tick * np.floor((min(ymins) - pad) / major_tick)
    ymax = major_tick * np.ceil((max(ymaxs) + pad) / major_tick)
    if np.isclose(ymin, ymax):
        ymin -= major_tick
        ymax += major_tick
    return ymin, ymax


def get_plot_ylim(base_ylim, eda_to_plot, overlay_eda_to_plot):
    """Optionally expand y limits so the anchored overlay is not clipped."""
    if not expand_ylim_for_overlay:
        return base_ylim

    ymins = [base_ylim[0]]
    ymaxs = [base_ylim[1]]

    for id_key, eda_data_i in eda_to_plot:
        if CCDC_ID_lookup[id_key][1] is False:
            continue

        ymin_i, ymax_i = get_stacked_bar_bounds(eda_data_i)
        ymins.append(ymin_i)
        ymaxs.append(ymax_i)

        overlay_eda_i = overlay_eda_to_plot.get(id_key)
        if overlay_eda_i is not None:
            ymin_i, ymax_i = get_overlay_bounds(eda_data_i, overlay_eda_i)
            ymins.append(ymin_i)
            ymaxs.append(ymax_i)

    return rounded_ylim(ymins, ymaxs, major_tick=Y_MAJOR_TICK, pad=1.0)


def overlay_percent_of_main(eda_data_i, overlay_eda_i):
    """Return abs(molecular) / abs(periodic) * 100 for each matching component."""
    percentages = {}
    for contribution_name, overlay_val in overlay_eda_i.items():
        main_val = eda_data_i.get(contribution_name)
        if main_val is None or overlay_val is None:
            percentages[contribution_name] = None
            continue
        if np.isclose(main_val, 0.0, atol=1e-12):
            raise ZeroDivisionError(
                f"cannot form a percentage for {contribution_name}: the periodic "
                "value is zero."
            )
        percentages[contribution_name] = 100.0 * abs(overlay_val) / abs(main_val)
    return percentages


# -----------------------------------------------------------------------------
# Drawing
# -----------------------------------------------------------------------------

def setup_axis(ax, plot_ylim, major_tick=Y_MAJOR_TICK, minor_tick=Y_MINOR_TICK):
    ax.yaxis.set_major_locator(MultipleLocator(major_tick))
    ax.yaxis.set_minor_locator(MultipleLocator(minor_tick))
    ax.grid(which='major', axis='y', linestyle='-', linewidth=1, color='k', zorder=-10)
    ax.set_axisbelow(True)
    ax.set_ylim(*plot_ylim)


def finish_axis(ax, x_tick_titles, legend_handles, legend_ncol=LEGEND_NCOL):
    """Set the x axis and draw the legend in LEGEND_ORDER, not stacking order."""
    x = np.arange(1, len(x_tick_titles) + 1)
    x_ticks_center = x - width / 3 - width / 6
    ax.set_xticks(x_ticks_center)
    ax.set_xlim(np.min(x_ticks_center) - width / 2, np.max(x_ticks_center) + width / 2)
    ax.set_xticklabels(x_tick_titles)
    ax.set_xlabel('')
    ax.set_ylabel(ylabel)

    if legend_handles:
        missing = [name for name in legend_handles if name not in LEGEND_ORDER]
        if missing:
            raise KeyError(f"components {missing} are plotted but not in LEGEND_ORDER")
        ordered = [name for name in LEGEND_ORDER if name in legend_handles]
        ax.legend(
            [legend_handles[name] for name in ordered],
            [LEGEND_LABELS[name] for name in ordered],
            loc='lower left',
            bbox_to_anchor=(0., 0.975),
            ncol=legend_ncol,
            frameon=False,
        )


def plot_component_stack(ax, plot_index, eda_data_i, legend_handles=None):
    """Plot one solid stacked component bar group (the periodic data)."""
    current_baseline = 0.0

    for contribution_name, energy_val in eda_data_i.items():
        if energy_val is None or energy_val < 0:
            continue
        p = ax.bar(
            plot_index - 2 * width / 3,
            energy_val,
            width / 3,
            bottom=current_baseline,
            color=colors_map[contribution_name],
        )
        if legend_handles is not None:
            legend_handles[contribution_name] = p
        current_baseline += energy_val

    for contribution_name, energy_val in eda_data_i.items():
        if energy_val is None or energy_val >= 0:
            continue
        p = ax.bar(
            plot_index - width / 3,
            energy_val,
            width / 3,
            bottom=current_baseline,
            color=colors_map[contribution_name],
        )
        if legend_handles is not None:
            legend_handles[contribution_name] = p
        current_baseline += energy_val


def plot_overlay(ax, plot_index, eda_data_i, overlay_eda_i):
    """Overlay the molecular dimer EDA as anchored, hatched outlines.

    Each overlay is drawn inside the matching periodic section, aligned to the
    edge named by OVERLAY_ANCHOR_EDGE, with a height of |molecular value|. A
    component missing either value is skipped with a warning; a component that
    the periodic EDA does not define at all is an error.
    """
    segments = get_component_bar_segments(eda_data_i, plot_index=plot_index)
    overlay_zorder = 2.5  # above solid bars, below text labels

    for contribution_name, energy_val in overlay_eda_i.items():
        if contribution_name not in eda_data_i:
            raise KeyError(
                f"no periodic section for molecular component {contribution_name}"
            )
        if energy_val is None or eda_data_i[contribution_name] is None:
            # An overlay is nested inside its periodic section, so without that
            # section there is nowhere to anchor it, and without a molecular
            # value there is no height to give it.
            side = "molecular" if energy_val is None else "periodic"
            print(f"Warning: skipping the {contribution_name} overlay for this "
                  f"system; the {side} value is not transcribed.")
            continue

        segment = segments[contribution_name]
        overlay_bottom, overlay_top = get_overlay_extent(segment, energy_val)

        container = ax.bar(
            segment["x"],
            overlay_top - overlay_bottom,
            width / 3,
            bottom=overlay_bottom,
            facecolor='none',
            edgecolor=colors_map_light[contribution_name],
            linewidth=2.0 * overlay_linewidth if OVERLAY_STROKE_INSIDE
                      else overlay_linewidth,
            hatch=overlay_hatch,
            zorder=overlay_zorder,
        )
        if OVERLAY_STROKE_INSIDE:
            for patch in container.patches:
                clip_stroke_inside(ax, patch)


def clip_stroke_inside(ax, patch):
    """Clip a rectangle patch to its own outline.

    Matplotlib strokes an edge centered on the outline, so half of it lies
    outside the rectangle and overlaps whatever it is drawn on top of. Clipping
    the patch to its own path removes that outer half; the caller compensates by
    stroking at twice the intended width.
    """
    x0, y0 = patch.get_x(), patch.get_y()
    x1, y1 = x0 + patch.get_width(), y0 + patch.get_height()
    clip_path = MplPath(
        [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)],
        [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO,
         MplPath.CLOSEPOLY],
    )
    patch.set_clip_path(clip_path, transform=ax.transData)


def clear_gridlines(ax, y_center, text_height, label=""):
    """Return y_center nudged so a label centered there clears every gridline.

    Only the major y gridlines are drawn, so only those are avoided. The move is
    to whichever side of the offending line is closer, and the result is clamped
    to the axis limits.
    """
    if not AVOID_GRIDLINE_COLLISIONS:
        return y_center

    half_band = 0.5 * text_height * (1.0 + 2.0 * GRIDLINE_CLEARANCE)
    ymin, ymax = ax.get_ylim()
    gridlines = [tick for tick in ax.yaxis.get_majorticklocs()
                 if ymin <= tick <= ymax]

    # A move puts the label exactly half_band from the offending line, so the
    # next pass compares two floats that are equal in exact arithmetic. Without
    # a tolerance the rounding decides, and when it goes the wrong way the label
    # is moved to the same place again until the retries run out and a warning
    # is printed about a label that was in fact already clear.
    tolerance = 1e-9 * max(1.0, abs(half_band))

    for _attempt in range(4):
        collisions = [tick for tick in gridlines
                      if abs(tick - y_center) < half_band - tolerance]
        if not collisions:
            return float(np.clip(y_center, ymin + half_band, ymax - half_band))
        tick = min(collisions, key=lambda t: abs(t - y_center))
        above, below = tick + half_band, tick - half_band
        y_center = above if (above - y_center) <= (y_center - below) else below

    print(f"Warning: could not clear the y gridlines for the {label} label; "
          "the major tick spacing is comparable to the text height.")
    return y_center


def spread_labels(centers, heights, min_gap=GUTTER_LABEL_MIN_GAP):
    """Move overlapping label centers apart, by as little as possible.

    `centers` and `heights` are in data units and must be ordered by center
    ascending. Two neighbors end up at least half of each of their heights
    apart, plus min_gap of the mean of those heights. Subject to that, the sum
    of the squared displacements from the given centers is minimized.

    That problem is isotonic regression once the required separations are
    subtracted off, and it is solved exactly below by pooling adjacent
    violators (PAVA), so gutter labels can never overlap.
    """
    if len(centers) < 2:
        return list(centers)

    separations = [0.5 * (lower + upper) * (1.0 + min_gap)
                   for lower, upper in zip(heights, heights[1:])]

    # In this frame the constraint "at least `separations[i]` apart" becomes
    # the plain constraint "non-decreasing", which is what PAVA solves.
    offsets = [0.0]
    for separation in separations:
        offsets.append(offsets[-1] + separation)
    targets = [center - offset for center, offset in zip(centers, offsets)]

    # Each block is [mean of its members, number of members].
    blocks = []
    for target in targets:
        blocks.append([target, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (lower_mean, lower_n), (upper_mean, upper_n) = blocks[-2], blocks[-1]
            pooled_n = lower_n + upper_n
            pooled_mean = (lower_mean * lower_n + upper_mean * upper_n) / pooled_n
            blocks[-2:] = [[pooled_mean, pooled_n]]

    fitted = []
    for mean, count in blocks:
        fitted.extend([mean] * count)
    return [value + offset for value, offset in zip(fitted, offsets)]


def fit_labels_in_axis(ax, centers, heights, label=""):
    """Shift a packed column of labels bodily until it is inside the y limits.

    Clipping each label individually would undo the separations that
    spread_labels just established, so the whole column moves together.
    """
    if not centers:
        return centers

    ymin, ymax = ax.get_ylim()
    lowest = min(center - 0.5 * height
                 for center, height in zip(centers, heights))
    highest = max(center + 0.5 * height
                  for center, height in zip(centers, heights))

    if (highest - lowest) > (ymax - ymin):
        print(f"Warning: the {label} gutter labels need "
              f"{highest - lowest:.1f} kcal/mol but the axis is only "
              f"{ymax - ymin:.1f} tall; they cannot all be separated. Drop "
              "FONT_SIZE or widen ylim.")
        return centers

    shift = 0.0
    if lowest < ymin:
        shift = ymin - lowest
    elif highest > ymax:
        shift = ymax - highest
    return [center + shift for center in centers]


def points_to_data(ax, points):
    """Convert a length in points to (x, y) lengths in data units."""
    pixels = points * ax.figure.dpi / 72.0
    inv = ax.transData.inverted()
    x_at_zero, y_at_zero = inv.transform((0.0, 0.0))
    x_at_len, y_at_len = inv.transform((pixels, pixels))
    return abs(x_at_len - x_at_zero), abs(y_at_len - y_at_zero)


def label_margin_points():
    """Half-margin the current label style adds around the text, in points.

    A halo is stroked centered on the glyph outline, so it extends half its
    linewidth beyond the ink. A box extends by its padding, which matplotlib
    expresses in units of the font size.
    """
    if IN_BAR_LABEL_STYLE == "plain":
        return 0.0
    if IN_BAR_LABEL_STYLE == "halo":
        return 0.5 * IN_BAR_LABEL_HALO_LINEWIDTH
    if IN_BAR_LABEL_STYLE == "box":
        return IN_BAR_LABEL_BOX_PAD * plt.rcParams['font.size']
    raise ValueError(
        f"IN_BAR_LABEL_STYLE is {IN_BAR_LABEL_STYLE!r}; expected 'plain', "
        "'halo' or 'box'."
    )


def measure_label_size(ax, renderer, text_string, with_style=True):
    """Return (width, height) of a label in data units, margin included.

    The string is laid out with the real text machinery -- with usetex that
    means the actual TeX box -- rather than approximated from the font size, so
    the fit test knows how much room the glyphs plus their halo really need.
    """
    probe = ax.text(0.0, 0.0, text_string, ha="center", va="center")
    extent = probe.get_window_extent(renderer=renderer)
    probe.remove()

    inv = ax.transData.inverted()
    x0, y0 = inv.transform((extent.x0, extent.y0))
    x1, y1 = inv.transform((extent.x1, extent.y1))

    margin_x, margin_y = (points_to_data(ax, label_margin_points())
                          if with_style else (0.0, 0.0))
    return abs(x1 - x0) + 2.0 * margin_x, abs(y1 - y0) + 2.0 * margin_y


def _label_legibility(contribution_name):
    """Return (text kwargs, path effects) for a label drawn over a hatch."""
    if contribution_name is None or IN_BAR_LABEL_STYLE == "plain":
        return {}, None

    fill_color = colors_map[contribution_name]
    if IN_BAR_LABEL_STYLE == "halo":
        return {}, [patheffects.withStroke(
            linewidth=IN_BAR_LABEL_HALO_LINEWIDTH, foreground=fill_color)]
    if IN_BAR_LABEL_STYLE == "box":
        return {"bbox": dict(boxstyle=f"round,pad={IN_BAR_LABEL_BOX_PAD}",
                             facecolor=fill_color, edgecolor="none")}, None
    raise ValueError(
        f"IN_BAR_LABEL_STYLE is {IN_BAR_LABEL_STYLE!r}; expected 'plain', "
        "'halo' or 'box'."
    )


def _draw_label(ax, x, y, text, ha, va, color, override, style_component=None):
    """Draw one label, after applying a user override of x/y/ha/va/color.

    style_component names the component whose fill the label sits on, which
    selects the halo/box treatment; pass None for a label drawn outside a bar.
    """
    override = override or {}
    text_kwargs, effects = _label_legibility(style_component)
    artist = ax.text(
        override.get("x", x),
        override.get("y", y),
        text,
        ha=override.get("ha", ha),
        va=override.get("va", va),
        color=override.get("color", color),
        zorder=4.0,
        **text_kwargs,
    )
    if effects is not None:
        artist.set_path_effects(effects)


def _component_overrides(id_key, contribution_name, which):
    return LABEL_OVERRIDES.get(id_key, {}).get(contribution_name, {}).get(which, {})


def strip_leading_sign(text):
    """Split a label into its leading sign and the rest.

    "$+41.5$" -> ("+", "$41.5$"); "$67\\%$" -> ("", "$67\\%$").
    """
    if text.startswith("$") and len(text) > 2 and text[1] in "+-":
        return text[1], "$" + text[2:]
    return "", text


def measure_sign_and_body(ax, renderer, text):
    """Return (sign advance, body width) of a label in data units.

    The sign advance is taken as the difference between the signed and unsigned
    strings, so it is the real typeset advance in that context rather than the
    width of a standalone glyph.
    """
    sign, body = strip_leading_sign(text)
    body_width, _ = measure_label_size(ax, renderer, body)
    if not sign:
        return 0.0, body_width
    full_width, _ = measure_label_size(ax, renderer, text)
    return max(0.0, full_width - body_width), body_width


def get_column_alignment(ax, renderer, x_center, texts):
    """x at which the first digit of every label in a bar column is placed.

    The labels' bounding block -- widest sign hanging left, widest body to the
    right -- is centered on the bar, so the column looks centered even though
    each label is set flush left from the alignment line.
    """
    widest_sign = 0.0
    widest_body = 0.0
    for text in texts:
        sign_width, body_width = measure_sign_and_body(ax, renderer, text)
        widest_sign = max(widest_sign, sign_width)
        widest_body = max(widest_body, body_width)
    return x_center + 0.5 * (widest_sign - widest_body), widest_sign + widest_body


def anchor_label_in_region(ax, hatch_region, section_region, anchor):
    """Return (y, va) for a percentage: centered on the hatch, or on an edge.

    "top" uses va="top"; "bottom" uses va="baseline", not va="bottom", because
    a percentage has no descenders, so its baseline is its ink bottom. Both
    sit one halo half width plus the clearance inside the section's edge.
    """
    if anchor == "center":
        return 0.5 * (hatch_region[0] + hatch_region[1]), "center"

    _margin_x, halo = points_to_data(ax, label_margin_points())
    bottom, top = section_region
    if anchor == "top":
        _mx, clearance = points_to_data(ax, PERCENT_LABEL_EDGE_CLEARANCE)
        return top - halo - clearance, "top"
    if anchor == "bottom":
        _mx, clearance = points_to_data(ax, PERCENT_LABEL_BOTTOM_CLEARANCE)
        return bottom + halo + clearance, "baseline"
    raise ValueError(
        f"PERCENT_LABEL_ANCHOR gives {anchor!r}; expected 'center', 'top' or "
        "'bottom'."
    )


def place_in_bar_label(ax, renderer, text, x_center, alignment_x):
    """Return (x, ha) for a label inside a bar, honoring ALIGN_IN_BAR_LABELS."""
    if not ALIGN_IN_BAR_LABELS or alignment_x is None:
        return x_center, "center"
    sign_width, _ = measure_sign_and_body(ax, renderer, text)
    return alignment_x - sign_width, "left"


def choose_label_region(regions, preference, label_height,
                        padding=LABEL_FIT_PADDING):
    """Return the first region in `preference` tall enough for the label.

    Every entry but the last must clear `padding` times the label height; the
    last is a last resort and only has to clear the label itself. If nothing
    does, the last entry is returned anyway and the caller reports it.
    """
    for position, region_key in enumerate(preference):
        bottom, top = regions[region_key]
        is_last_resort = position == len(preference) - 1
        required = label_height if is_last_resort else padding * label_height
        if (top - bottom) >= required:
            return region_key
    return preference[-1]


def get_gutter_gap(ax, plot_index, segment):
    """Horizontal room left of a bar before the previous panel's bars, in data units."""
    left_edge = segment["x"] - width / 6
    if plot_index <= 1:
        neighbor_edge = ax.get_xlim()[0]
    else:
        # right edge of the previous group's negative-value bar
        neighbor_edge = (plot_index - 1) - width / 3 + width / 6
    return left_edge - neighbor_edge


def annotate_values_and_percentages(ax, plot_index, id_key,
                                    eda_data_i, overlay_eda_i):
    """Main-figure labels: the molecular percentage plus the periodic energy.

    See LABEL PLACEMENT in the user decisions block for the rule. Runs in four
    passes -- decide every region, work out the per-column digit alignment from
    the labels that ended up inside a bar, draw those, then pack and draw the
    gutter -- because the alignment depends on which labels stayed in, and the
    gutter packing depends on where all of the labels that left want to sit.
    Returns the placement actually chosen per component so it can be printed.

    A component with no periodic value has no section and gets no label at all.
    A component with a periodic but no molecular value has a section but no
    hatch, so there is no percentage to draw and no hatch/solid split to place
    it in: the periodic value takes the whole section, or the gutter if the
    section is too short to hold it.
    """
    segments = get_component_bar_segments(eda_data_i, plot_index=plot_index)
    percentages = overlay_percent_of_main(eda_data_i, overlay_eda_i)
    renderer = ax.figure.canvas.get_renderer()
    placements = {}
    decisions = []

    # Pass 1: choose a region for every label.
    for contribution_name, periodic_value in eda_data_i.items():
        if periodic_value is None:
            continue        # no section was drawn, so there is nothing to label
        segment = segments[contribution_name]
        molecular_value = overlay_eda_i.get(contribution_name)

        value_text = VALUE_LABEL_FMT.format(periodic_value)
        _value_w, value_h = measure_label_size(ax, renderer, value_text)

        if molecular_value is None:
            section = (segment["lower"], segment["upper"])
            fits = (section[1] - section[0]) >= LABEL_FIT_PADDING * value_h
            value_where = ("section" if fits or not VALUE_TO_GUTTER_WHEN_NO_ROOM
                           else "gutter")
            decisions.append({
                "name": contribution_name,
                "segment": segment,
                "value_text": value_text,
                "value_h": value_h,
                "value_where": value_where,
                "percent_text": None,
                "percent_region": None,
                "percent_where": "none",
                "percent_anchor": "center",
                "regions": {"section": section, "solid": section},
            })
            placements[contribution_name] = ("none", value_where)
            continue

        percent_text = PERCENT_LABEL_FMT.format(percentages[contribution_name])
        _percent_w, percent_h = measure_label_size(ax, renderer, percent_text)

        regions = {
            "hatch":   get_overlay_extent(segment, molecular_value),
            "solid":   get_exposed_extent(segment, molecular_value),
            "section": (segment["lower"], segment["upper"]),
        }

        # A label centered in a region at least as tall as itself keeps its halo
        # inside that region, and the halo is the section's own fill color, so it
        # never reaches another component.
        percent_where = choose_label_region(
            regions, PERCENT_REGION_PREFERENCE, percent_h)
        percent_region = regions[percent_where]
        if contribution_name not in PERCENT_LABEL_ANCHOR:
            raise KeyError(
                f"no PERCENT_LABEL_ANCHOR entry for {contribution_name!r}. Add "
                "one rather than defaulting it; which edge the label hangs from "
                "decides which neighbor its halo reaches into."
            )
        percent_anchor = PERCENT_LABEL_ANCHOR[contribution_name]
        if percent_anchor == "bottom":
            _mx, halo_y = points_to_data(ax, label_margin_points())
            _mx2, clear_y = points_to_data(ax, PERCENT_LABEL_BOTTOM_CLEARANCE)
            ink_bottom = segment["lower"] + halo_y + clear_y
            headroom = regions["hatch"][0] - ink_bottom
            if headroom < 0.0:
                print(f"Warning: the {contribution_name} percentage for "
                      f"CCDC_{id_key} is anchored to the bottom edge but "
                      f"PERCENT_LABEL_BOTTOM_CLEARANCE has lifted its ink "
                      f"{-headroom:.2f} kcal/mol ABOVE the overlay's bottom "
                      "edge, so it reads as anchored to the overlay instead. "
                      "Lower the clearance or thin IN_BAR_LABEL_HALO_LINEWIDTH.")
            else:
                print(f"  {contribution_name} percentage for CCDC_{id_key}: ink "
                      f"sits {halo_y + clear_y:.2f} kcal/mol above the section "
                      f"bottom, {headroom:.2f} below the overlay")
        # An edge-anchored label is measured against the section it is pinned
        # inside, not against the overlay, since the section edge is the
        # boundary that matters.
        anchor_span = (regions["section"] if percent_anchor != "center"
                       else percent_region)
        if (anchor_span[1] - anchor_span[0]) < percent_h:
            if percent_anchor == "center":
                spills = "both of its neighbors"
            elif percent_anchor == "top":
                spills = "the component below it"
            else:
                spills = "the component above it"
            print(f"Note: the {contribution_name} percentage for CCDC_{id_key} "
                  f"is {percent_h:.2f} kcal/mol tall including its "
                  f"{IN_BAR_LABEL_STYLE} margin but its section is only "
                  f"{anchor_span[1] - anchor_span[0]:.2f}, so it overhangs onto "
                  f"{spills}. Anchored {percent_anchor}; see "
                  "PERCENT_LABEL_ANCHOR.")

        # The value keeps the exposed solid only if the percentage took the
        # hatch and the solid still holds it; otherwise it leaves the bar.
        exposed_bottom, exposed_top = regions["solid"]
        value_fits_in_solid = (exposed_top - exposed_bottom) >= LABEL_FIT_PADDING * value_h
        if percent_where == "hatch" and value_fits_in_solid:
            value_where = "solid"
        elif VALUE_TO_GUTTER_WHEN_NO_ROOM:
            value_where = "gutter"
        else:
            value_where = "section"
            if (segment["upper"] - segment["lower"]) < value_h:
                print(f"Warning: the {contribution_name} value for CCDC_{id_key} "
                      "does not fit its section and VALUE_TO_GUTTER_WHEN_NO_ROOM "
                      "is False; it will overhang.")

        decisions.append({
            "name": contribution_name,
            "segment": segment,
            "value_text": value_text,
            "value_h": value_h,
            "value_where": value_where,
            "percent_text": percent_text,
            "percent_region": percent_region,
            "percent_where": percent_where,
            "percent_anchor": percent_anchor,
            "regions": regions,
        })
        placements[contribution_name] = (percent_where, value_where)

    # Pass 2: one alignment line per bar column, from the labels that stayed in.
    texts_by_column = {}
    for decision in decisions:
        column_x = decision["segment"]["x"]
        texts = texts_by_column.setdefault(column_x, [])
        if decision["percent_text"] is not None:
            texts.append(decision["percent_text"])
        if decision["value_where"] != "gutter":
            texts.append(decision["value_text"])

    alignment_by_column = {}
    for column_x, texts in texts_by_column.items():
        alignment_x, block_width = get_column_alignment(ax, renderer, column_x, texts)
        alignment_by_column[column_x] = alignment_x
        if block_width > width / 3.0:
            print(f"Warning: the in-bar labels at x = {column_x:.3f} for "
                  f"CCDC_{id_key} span {block_width:.3f}, wider than the "
                  f"{width / 3.0:.3f} bar; they will reach into the neighboring "
                  "column.")

    # Pass 3: draw.
    gutter_labels = []
    for decision in decisions:
        contribution_name = decision["name"]
        segment = decision["segment"]
        column_x = segment["x"]
        alignment_x = alignment_by_column.get(column_x)

        if decision["percent_text"] is not None:
            percent_x, percent_ha = place_in_bar_label(
                ax, renderer, decision["percent_text"], column_x, alignment_x)
            percent_y, percent_va = anchor_label_in_region(
                ax, decision["percent_region"], decision["regions"]["section"],
                decision["percent_anchor"])
            _draw_label(
                ax, percent_x, percent_y,
                decision["percent_text"], percent_ha, percent_va,
                component_label_color(contribution_name),
                _component_overrides(id_key, contribution_name, "percent"),
                style_component=contribution_name,
            )

        value_where = decision["value_where"]
        if value_where != "gutter":
            region = decision["regions"]["solid" if value_where == "solid" else "section"]
            value_x, value_ha = place_in_bar_label(
                ax, renderer, decision["value_text"], column_x, alignment_x)
            _draw_label(
                ax, value_x, 0.5 * (region[0] + region[1]), decision["value_text"],
                value_ha, "center", component_label_color(contribution_name),
                _component_overrides(id_key, contribution_name, "value"),
                style_component=contribution_name,
            )
        else:
            # Left of the bar, centered on the whole section -- unless the
            # section spans zero, in which case center between zero and its
            # most negative edge so the label clears the zero gridline.
            if segment["lower"] < 0.0 < segment["upper"]:
                value_y = 0.5 * segment["lower"]
            else:
                value_y = 0.5 * (segment["lower"] + segment["upper"])
            # Clearing the gridlines first makes it the preference and keeps
            # packing, below, the thing that actually decides the positions.
            value_y = clear_gridlines(
                ax, value_y, decision["value_h"],
                label=f"{id_key} {contribution_name} value")

            value_w, _ = measure_label_size(ax, renderer, decision["value_text"])
            gap = get_gutter_gap(ax, plot_index, segment)
            if value_w + GUTTER_LABEL_PAD_X * width > gap:
                print(f"Warning: the {contribution_name} gutter label for "
                      f"CCDC_{id_key} is {value_w:.3f} wide but only {gap:.3f} is "
                      "free to the left of the bar; it will reach into the "
                      "neighboring panel.")

            gutter_labels.append({
                "name": contribution_name,
                "text": decision["value_text"],
                "y": value_y,
                "height": decision["value_h"],
                "x": column_x - width / 6 - GUTTER_LABEL_PAD_X * width,
            })

    # Pass 4: pack the gutter, then draw it. Every label's natural position is
    # known by now, which is what lets the column be solved in one go instead of
    # each label being nudged clear of whatever happened to be placed already.
    gutter_labels.sort(key=lambda item: item["y"])
    packed = spread_labels([item["y"] for item in gutter_labels],
                           [item["height"] for item in gutter_labels])
    packed = fit_labels_in_axis(ax, packed,
                                [item["height"] for item in gutter_labels],
                                label=f"CCDC_{id_key}")
    for item, value_y in zip(gutter_labels, packed):
        moved = value_y - item["y"]
        if abs(moved) > 0.01:
            print(f"  packed the {item['name']} gutter label for CCDC_{id_key} "
                  f"{moved:+.2f} kcal/mol to clear its neighbors")
        _draw_label(
            ax, item["x"], value_y, item["text"], "right", "center",
            colors_map[item["name"]],
            _component_overrides(id_key, item["name"], "value"),
        )

    # Packing is exact, so this can only fire if a LABEL_OVERRIDES entry put a
    # label back on top of another one.
    drawn = sorted(
        ((_component_overrides(id_key, item["name"], "value").get("y", value_y),
          item["name"], item["height"])
         for item, value_y in zip(gutter_labels, packed)),
        key=lambda item: item[0],
    )
    for (lower_y, lower_name, lower_h), (upper_y, upper_name, upper_h) in zip(
            drawn, drawn[1:]):
        if (upper_y - 0.5 * upper_h) < (lower_y + 0.5 * lower_h):
            print(f"Warning: the {lower_name} and {upper_name} gutter labels for "
                  f"CCDC_{id_key} overlap at y = {lower_y:.2f} and {upper_y:.2f}, "
                  "which only a LABEL_OVERRIDES entry can cause now. Remove or "
                  "adjust it.")

    return placements


def annotate_in_hatch(ax, plot_index, id_key, eda_data_i, overlay_eda_i,
                      labels_by_component):
    """Secondary figures: one label per component, centered in the hatch.

    Uses the same per-column digit alignment as the main figure. A component
    without both a periodic section and a molecular value has no hatch to
    center a label in, and is skipped.
    """
    segments = get_component_bar_segments(eda_data_i, plot_index=plot_index)
    renderer = ax.figure.canvas.get_renderer()

    labels_by_component = {
        name: label for name, label in labels_by_component.items()
        if name in segments and overlay_eda_i.get(name) is not None
    }

    texts_by_column = {}
    for contribution_name, label in labels_by_component.items():
        texts_by_column.setdefault(segments[contribution_name]["x"], []).append(label)
    alignment_by_column = {
        column_x: get_column_alignment(ax, renderer, column_x, texts)[0]
        for column_x, texts in texts_by_column.items()
    }

    for contribution_name, label in labels_by_component.items():
        segment = segments[contribution_name]
        overlay_bottom, overlay_top = get_overlay_extent(
            segment, overlay_eda_i[contribution_name])
        label_x, label_ha = place_in_bar_label(
            ax, renderer, label, segment["x"], alignment_by_column.get(segment["x"]))
        _draw_label(
            ax, label_x, 0.5 * (overlay_bottom + overlay_top),
            label, label_ha, "center",
            component_label_color(contribution_name),
            _component_overrides(id_key, contribution_name, "value"),
            style_component=contribution_name,
        )


def make_component_value_labels(component_values):
    """Format component energies as signed kcal/mol labels."""
    return {name: VALUE_LABEL_FMT.format(value)
            for name, value in component_values.items() if value is not None}


def make_percent_labels(eda_data_i, overlay_eda_i):
    """Format molecular/periodic component percentages as labels."""
    percentages = overlay_percent_of_main(eda_data_i, overlay_eda_i)
    return {name: PERCENT_LABEL_FMT.format(value)
            for name, value in percentages.items() if value is not None}


def make_same_geometry_overlay_plot(eda_to_plot, overlay_eda_to_plot,
                                    annotation_mode, output_stem):
    """Solid periodic bars + hatched molecular overlay, configurable labels.

    The bars are drawn and the layout is finalized before any label is placed,
    so the data-unit text height used by the fit test is the one that will
    actually be rendered.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    plot_ylim = get_plot_ylim(ylim, eda_to_plot, overlay_eda_to_plot)
    setup_axis(ax, plot_ylim)

    x_tick_titles = []
    legend_handles = {}
    groups = []

    for id_key, eda_data_i in eda_to_plot:
        title, plot_bool = CCDC_ID_lookup[id_key]
        if plot_bool is False:
            print(f"Skipping {title}")
            continue

        x_tick_titles.append(title)
        plot_index = len(x_tick_titles)
        groups.append((plot_index, id_key, eda_data_i))

        plot_component_stack(ax, plot_index, eda_data_i, legend_handles=legend_handles)

        overlay_eda_i = overlay_eda_to_plot.get(id_key)
        if overlay_eda_i is None:
            raise KeyError(
                f"no molecular overlay data for CCDC_{id_key}. Either add it to "
                f"{MOLECULAR_DATA_FILE} or set its CCDC_ID_lookup flag to False."
            )
        plot_overlay(ax, plot_index, eda_data_i, overlay_eda_i)

    finish_axis(ax, x_tick_titles, legend_handles)
    plt.tight_layout(rect=[0, 0, 1, 1])
    fig.canvas.draw()   # freeze the layout before measuring text for the fit test

    for plot_index, id_key, eda_data_i in groups:
        overlay_eda_i = overlay_eda_to_plot[id_key]
        periodic_total_value = _sum_or_none(eda_data_i.values())

        if annotation_mode == "periodic_values":
            placements = annotate_values_and_percentages(
                ax, plot_index, id_key, eda_data_i, overlay_eda_i)
            for name, (percent_where, value_where) in placements.items():
                print(f"  {CCDC_ID_lookup[id_key][0].replace(chr(10), ' '):22s} "
                      f"{name:18s} percent in {percent_where:7s}, value in {value_where}")
            total_label_value = periodic_total_value
        elif annotation_mode == "molecular_values":
            annotate_in_hatch(ax, plot_index, id_key, eda_data_i, overlay_eda_i,
                              make_component_value_labels(overlay_eda_i))
            total_label_value = _sum_or_none(overlay_eda_i.values())
        elif annotation_mode == "molecular_percent":
            annotate_in_hatch(ax, plot_index, id_key, eda_data_i, overlay_eda_i,
                              make_percent_labels(eda_data_i, overlay_eda_i))
            total_label_value = periodic_total_value
        else:
            raise ValueError(f"Unknown annotation_mode: {annotation_mode}")

        # A sum over an incomplete set of components is not a cohesive energy,
        # so an incomplete bar carries no total label rather than a partial one
        # that would read as the total.
        if periodic_total_value is None or total_label_value is None:
            missing = [name for name, value in eda_data_i.items()
                       if value is None]
            missing += [name for name, value in overlay_eda_i.items()
                        if value is None and name not in missing]
            print(f"Warning: no total label for CCDC_{id_key}; "
                  f"{sorted(missing)} not transcribed. A sum without them is "
                  "not a total.")
            continue

        ax.text(
            plot_index - width / 3,
            periodic_total_value - TOTAL_LABEL_OFFSET,
            VALUE_LABEL_FMT.format(total_label_value),
            ha="center",
            va='top',
        )

    if SAVE_PDF:
        plt.savefig(f"{output_stem}.pdf")
        print(f"wrote {output_stem}.pdf")
    if SAVE_PNG:
        plt.savefig(f"{output_stem}.png", dpi=PNG_DPI)
        print(f"wrote {output_stem}.png")
    plt.close(fig)


def main():
    periodic_eda = load_extracted_eda_data(
        PERIODIC_DATA_FILE,
        PERIODIC_COMPONENT_KEYS,
        PERIODIC_CORRECTIONS,
        N_FRAGMENTS_PERIODIC,
        total_includes_corrections=True,
        label="periodic",
    )
    molecular_eda = load_extracted_eda_data(
        MOLECULAR_DATA_FILE,
        MOLECULAR_COMPONENT_KEYS,
        MOLECULAR_CORRECTIONS,
        N_FRAGMENTS_MOLECULAR,
        total_includes_corrections=False,
        label="molecular",
    )

    unknown = [key for key in periodic_eda if key not in CCDC_ID_lookup]
    if unknown:
        raise KeyError(f"systems {unknown} are in the periodic data but not in "
                       "CCDC_ID_lookup; add a title and a plot flag for them.")

    missing = [key for key in PLOT_ORDER if key not in periodic_eda]
    if missing:
        raise KeyError(f"PLOT_ORDER asks for {missing}, which are not in "
                       f"{PERIODIC_DATA_FILE}.")

    print_component_table(periodic_eda, molecular_eda)

    eda_to_plot = [(key, periodic_eda[key]) for key in PLOT_ORDER]

    print("")
    print("Label placement chosen per component (see LABEL PLACEMENT):")
    for mode in ("periodic_values",):
        make_same_geometry_overlay_plot(eda_to_plot, molecular_eda, mode,
                                        OUTPUT_STEMS[mode])


if __name__ == "__main__":
    main()

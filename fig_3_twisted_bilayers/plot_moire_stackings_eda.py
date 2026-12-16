import json
import os
import sys
import tempfile

# matplotlib keeps its TeX cache under ~/.cache/matplotlib, which is on NFS here. With
# usetex=True every label is rendered in a TemporaryDirectory inside that cache, and
# NFS silly-rename leaves a .nfsXXXX entry behind so the cleanup rmdir fails with
# OSError [Errno 39] Directory not empty, killing the script partway through savefig.
# Putting the cache on local disk sidesteps it. Set MPLCONFIGDIR yourself to override.
# Must happen before matplotlib is imported, since it reads this at import time.
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(tempfile.gettempdir(), f"matplotlib-{os.getenv('USER', 'user')}"),
)

import numpy as np
import matplotlib as mpl

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib import rc

from scipy.constants import physical_constants, N_A, calorie, kilo, micro
E_h, unit, rel_unc = physical_constants["Hartree energy"]
hartree_to_eV = physical_constants["Hartree energy in eV"][0]
hartree_to_meV = hartree_to_eV * 1e3
print(E_h, unit, rel_unc)
hartree_to_kJmol = E_h * N_A / 1000.0
J_per_kcal = calorie * kilo
hartree_to_kcalmol = E_h * N_A / J_per_kcal
# The frozen decomposition block is printed in kJ/mol, unlike the rest of the
# "eda" dict, which is in Hartree. Both routes end in meV/Angstrom^2.
kJmol_to_meV = 1e3 / N_A / physical_constants["electron volt"][0] * 1e3

rc('text', usetex=True)
rc('font', family='serif')  # LaTeX default is Computer Modern
plt.rcParams['font.size'] = 10

data_dir = "version_2/qcpbc_771_kmesh/grid_sg_1_solv/json_data/"

# stacking -> (axis label, plot?)

CCDC_ID_lookup = {
    "AA":  (r"$AA$", True),
    "ABSe": (r"$AB_\mathrm{Se}$", True),
    "ABW": (r"$AB_\mathrm{W}$", True),
    "BR": (r"BR", True),
}

colors = ["#662D91", "#00ADDC", "#F15A22", "#FDB913", "#00A651"]

# Same assignment as figure 2
colors_map = {
    "Electrostatics"  : colors[4],   # green
    "Pauli Repulsion" : colors[0],   # purple
    "Dispersion"      : colors[1],   # blue
    "Polarization"    : colors[2],   # orange
    "Charge Transfer" : colors[3] }  # yellow

# Order the stackings are plotted in, left to right.
ORDER = ["AA", "ABSe", "BR", "ABW"]

width=0.8
ylim = (-40, 50)

INBAR_LABEL_MIN = 100.0   # a section taller than this carries its label inside, in white
GUTTER_START    = -1.0    # y of the first stacked label in the left gutter
GUTTER_STEP     = 7.0     # vertical drop between successive gutter labels
GRIDLINE_SPACING = 30     # matches the major y locator; nudges gutter labels off gridlines
TOTAL_LABEL_Y    = -35.0  # aligned row of totals, below the deepest stack (~-29.4)
ylabel = "Interlayer Binding Energy (meV/\\AA$^2$)"



def load_jsons_from_dir(directory):
    json_files = []

    for entry in os.scandir(directory):
        if entry.is_file() and entry.name.lower().endswith('.json'):
            if not any(key.lower()+"_"  in entry.name.lower() for key in CCDC_ID_lookup):
                continue
            if "WSe".lower() not in entry.name.lower():
                continue
            try:
                with open(entry.path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                json_files.append({
                    "name": entry.name,
                    "data": data,
                })
            except json.JSONDecodeError as e:
                print(f"Skipping {entry.name}: invalid JSON ({e})")
                json_files.append({"name":entry.name, "data":{}})
            except OSError as e:
                print(f"Skipping {entry.name}: cannot open file ({e})")
    return json_files

EMPTY_EDA = {"Electrostatics" : 0, "Pauli Repulsion" : 0, "Dispersion" : 0,
             "Polarization" : 0, "Charge Transfer" : 0}


def get_stacking_from_name(filename):
    """Pick the stacking out of the filename.

    Match whole underscore fields, not substrings: "AB" prefixes both ABSe and ABW.
    """
    fields = filename.split(".")[0].split("_")
    matches = [key for key in CCDC_ID_lookup if key in fields]
    if len(matches) != 1:
        raise ValueError(f"cannot identify stacking in {filename!r}: matched {matches}")
    return matches[0]


def get_eda_from_json(qcpbc_data):
    print(qcpbc_data["name"])
    title = get_stacking_from_name(qcpbc_data["name"])
    print(title)
    if not qcpbc_data["data"]:
        return title, dict(EMPTY_EDA)

    lattice_vecs  = qcpbc_data["data"]["lattice_vectors"]
    area_angstrom_sq = np.linalg.norm(np.cross(lattice_vecs[0], lattice_vecs[1]))
    eda_data = {}
    raw_eda_data = qcpbc_data["data"]["eda"]

    frz_decomp = raw_eda_data["frz_decomp"]
    if frz_decomp.get("units") != "kJ/mol":
        raise ValueError(f"unexpected frz_decomp units: {frz_decomp.get('units')!r}")
    ortho = frz_decomp["ortho"]

    residual = frz_decomp["frozen"] - (ortho["elec"] + ortho["pauli"] + ortho["disp"])
    if abs(residual) > 0.01:
        print(f"WARNING: frozen decomposition leaves {residual:+.4f} kJ/mol unassigned")

    frz_scale = kJmol_to_meV / area_angstrom_sq
    eda_data["Electrostatics"]  = ortho["elec"]  * frz_scale
    eda_data["Pauli Repulsion"] = ortho["pauli"] * frz_scale
    eda_data["Dispersion"]      = ortho["disp"]  * frz_scale

    hartree_scale = hartree_to_meV / area_angstrom_sq
    # Missing terms are omitted, not drawn as zero.
    if "polarization" in raw_eda_data and "frozen" in raw_eda_data:
        eda_data["Polarization"] = (raw_eda_data["polarization"] - raw_eda_data["frozen"]) * hartree_scale
    cp_corr = 0.0
    if "bsse" in raw_eda_data and raw_eda_data["bsse"] is True:
        cp_corr = raw_eda_data["frgm_cp_sum"] - raw_eda_data["frgm_sum"]
    if "polarization" in raw_eda_data and "charge_transfer" in raw_eda_data:
        eda_data["Charge Transfer"] = (raw_eda_data["charge_transfer"] - raw_eda_data["polarization"] - cp_corr) * hartree_scale

    title_pretty = CCDC_ID_lookup[title][0].replace("\n","")
    [print(f'{title_pretty:10} {key:40}: {value:+5.4f} meV/A^2') for key, value in eda_data.items()]

    return title, eda_data



all_data = load_jsons_from_dir(data_dir)
eda_to_plot = [get_eda_from_json(datum) for datum in all_data]
# os.scandir order is arbitrary; sort by ORDER.
eda_to_plot.sort(key=lambda kv: ORDER.index(kv[0]))

def bump_labels_off_gridlines(ax, texts, spacing, pad_frac=0.15):
    """Lift a label clear of the major gridline it straddles.

    The positive-section labels sit just above the top of their bar, so a bar ending
    a little below a gridline leaves its label sitting across that line. The label
    height in data units depends on the font size and the axis range, so the rendered
    extent is measured rather than assumed.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for txt in texts:
        (_, y0), (_, y1) = inv.transform(txt.get_window_extent(renderer).get_points())
        lo, hi = min(y0, y1), max(y0, y1)
        gridline = np.ceil(lo / spacing) * spacing
        if lo < gridline < hi:
            txt.set_y(gridline + pad_frac * (hi - lo))


fig = plt.figure(figsize=(3.25,3.25))
gs = fig.add_gridspec(nrows=1, ncols=1,wspace=0.19, hspace=0.0,left=0.18,right=0.99,top=0.8, bottom=0.15, height_ratios=[1])
ax = fig.add_subplot(gs[0, 0])

ax.yaxis.set_major_locator(MultipleLocator(30))
ax.yaxis.set_minor_locator(MultipleLocator(10))
ax.grid(which='major', axis='y', linestyle='-', linewidth=1, color='k', zorder=-10)
ax.set_axisbelow(True)
ax.set_ylim(*ylim)

x_tick_titles = []
legend_data = {}
positive_labels = []
plot_index = 0

for id_key, eda_data_i in eda_to_plot:
    title, plot_bool = CCDC_ID_lookup[id_key]
    if plot_bool is False:
        print(f"Skipping {title}")
        continue
    x_tick_titles.append(title)
    plot_index += 1
    current_baseline = 0.0
    for contribution_name, energy_val in eda_data_i.items():
        if energy_val < 0:
            continue
        p = ax.bar(plot_index-2*width/3, energy_val, width/3, bottom=current_baseline, color=colors_map[contribution_name])
        legend_data[contribution_name] = p
        current_baseline += energy_val
        if np.abs(energy_val) > INBAR_LABEL_MIN:
            ax.text(plot_index- 2*width/3,  current_baseline - energy_val/2, f"${energy_val:+3.1f}$", ha="center", color="white", va="center")
        else:        
            positive_labels.append(
                ax.text(plot_index-width/2,  current_baseline +  0.05, f"${energy_val:+3.1f}$", ha="center", color=colors_map[contribution_name], va="bottom"))
    side_baseline_max = GUTTER_START
    for contribution_name, energy_val in eda_data_i.items():
        if energy_val >= 0:
            continue
        p = ax.bar(plot_index-width/3, energy_val, width/3, bottom=current_baseline, color=colors_map[contribution_name])
        legend_data[contribution_name] = p
        current_baseline += energy_val
        if np.abs(energy_val) > INBAR_LABEL_MIN:
            ax.text(plot_index-width/3,  current_baseline - energy_val/2, f"${energy_val:+3.1f}$", ha="center", color="white", va="center")
        else:
            text_ymax = side_baseline_max
            if text_ymax > side_baseline_max:
                text_ymax = side_baseline_max - GUTTER_STEP
            if abs(text_ymax % GRIDLINE_SPACING) < 0.3:
                text_ymax -= GUTTER_STEP
            txt = ax.text(plot_index-1.55 * width/3,  text_ymax, f"${energy_val:+3.1f}$", ha="right", color=colors_map[contribution_name], va="top")
            side_baseline_max = side_baseline_max - GUTTER_STEP
        

    tot_e = sum(v for v in eda_data_i.values() if isinstance(v, float))
    ax.text(plot_index - width/2, TOTAL_LABEL_Y, f"${tot_e:+3.1f}$", ha="center", va='center')
    
bump_labels_off_gridlines(ax, positive_labels, GRIDLINE_SPACING)

x = np.arange(plot_index)

ax.set_xticks(x + 3*width/4)
ax.set_xlim(np.min(x)-3*width/16, np.max(x)+ 1.5* width)
ax.set_xticklabels(x_tick_titles)
ax.set_xlabel('')
ax.set_ylabel(ylabel, ha="left")
ax.yaxis.set_label_coords(-0.14, 0)

legend_labels, legend_plots = zip(*legend_data.items()) 
plt.legend(legend_plots, legend_labels, loc='lower left', bbox_to_anchor=(-0.135, 1.0), ncol=2, frameon=False, borderaxespad=0,columnspacing=0.5)

fig.text(
    0.02, 0.974, "(a)",
    ha='left', va='top',    # align to the top-left
)


plt.savefig("figure_3_panel_a_moire_eda.pdf")
plt.savefig("figure_3_panel_a_moire_eda.png", dpi=300)

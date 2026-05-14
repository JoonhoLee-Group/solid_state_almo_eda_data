import json
import os
import sys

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

rc('text', usetex=True)
rc('font', family='serif')  # LaTeX default is Computer Modern
plt.rcParams['font.size'] = 10

## global variables 

data_dir = "03_data/771_json_data"

# lookup for each file suffix to tuple of plotting title booling to control plotting

CCDC_ID_lookup = {
    "AA":  (r"$AA$", True),
    "ABSe": (r"$AB_\mathrm{Se}$", True),
    "ABW": (r"$AB_\mathrm{W}$", True),
    "BR": (r"BR", True),
}

colors = ["#662D91", "#00ADDC", "#F15A22", "#FDB913", "#00A651"]

colors_map = {
    "Dispersion"                         : colors[1],
    "Electrostatics and Pauli Repulsion" : colors[0],
    "Polarization"                       : colors[2],
    "Charge Transfer"                    : colors[3] }

## ploting global vars
width=0.8
ylim = (-40,20)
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

def get_eda_from_json(qcpbc_data):
    print(qcpbc_data["name"])
    title = qcpbc_data["name"].split(".")[0].split("_")[-3].replace("CCDC", "")
    print(title)
    if not qcpbc_data["data"]:
        return title, {"Dispersion" : 0, "Polarization" : 0, "Charge Transfer" : 0, "Electrostatics and Pauli Repulsion" : 0}
        
    lattice_vecs  = qcpbc_data["data"]["lattice_vectors"]
    area_angstrom_sq = np.linalg.norm(np.cross(lattice_vecs[0], lattice_vecs[1]))
    eda_data = {}
    raw_eda_data = qcpbc_data["data"]["eda"]
    # get D3 separate and nfrgm
    nfrgm = 0
    D3_frgm_tot = 0.0
    D3_frz_val = 0.0
    if "fragmo" in qcpbc_data["data"]:
        for key, value in qcpbc_data["data"]["fragmo"].items():
            if key.startswith("frgmt_"):
                nfrgm += 1
                if "energy_components" not in value:
                    continue
                energy_components = value["energy_components"]
                if "empirical_dispersion_correction" in energy_components:
                    D3_frgm_tot += energy_components["empirical_dispersion_correction"]
                elif "d3_correction" in energy_components:
                    D3_frgm_tot += energy_components["d3_correction"]
                else:
                    print("D3 correction not found in fragments")
    
    if "energy_components" in qcpbc_data["data"]["scfmi"]["frz"] and "d3_correction" in qcpbc_data["data"]["scfmi"]["frz"]["energy_components"]:
        D3_frz_val += qcpbc_data["data"]["scfmi"]["frz"]["energy_components"]["d3_correction"]
    else:
        print("D3 correction not found for frozen")
    disp_eda = D3_frz_val - D3_frgm_tot
    eda_data["Dispersion"] =  disp_eda
    if "frozen" in raw_eda_data and "frgm_sum" in raw_eda_data:
        eda_data["Electrostatics and Pauli Repulsion"] = (raw_eda_data["frozen"] - raw_eda_data["frgm_sum"] - disp_eda) 
    else:
        eda_data["Electrostatics and Pauli Repulsion"] = 0
    if "polarization" in raw_eda_data and "frozen" in raw_eda_data: 
        eda_data["Polarization"] = (raw_eda_data["polarization"] - raw_eda_data["frozen"]) 
    else:
        eda_data["Polarization"] = 0
    cp_corr = 0.0
    if "bsse" in raw_eda_data and raw_eda_data["bsse"] is True:
        cp_corr = raw_eda_data["frgm_cp_sum"] - raw_eda_data["frgm_sum"]
    if "polarization" in raw_eda_data and "charge_transfer" in raw_eda_data: 
        eda_data["Charge Transfer"] = (raw_eda_data["charge_transfer"] - raw_eda_data["polarization"] - cp_corr) 
    else:
        eda_data["Charge Transfer"] = 0
    print(E_h, area_angstrom_sq)
    eda_data_kcalmol = {k: v * 1e20 * E_h / area_angstrom_sq if isinstance(v, float) else v for k, v in eda_data.items()}
    eda_data_kcalmol = {k: v * hartree_to_meV / area_angstrom_sq if isinstance(v, float) else v for k, v in eda_data.items()}
    title_pretty = CCDC_ID_lookup[title][0].replace("\n","")
    [print(f'{title_pretty:10} {key:40}: {value:+5.4f} meV/A^2') for key, value in eda_data_kcalmol.items()]
    
    return title, eda_data_kcalmol



all_data = load_jsons_from_dir(data_dir)
eda_to_plot = [get_eda_from_json(datum) for datum in all_data]
eda_to_plot[0], eda_to_plot[3], eda_to_plot[2], eda_to_plot[1] = eda_to_plot[0], eda_to_plot[2], eda_to_plot[3], eda_to_plot[1]

fig = plt.figure(figsize=(3.25,3.25))
gs = fig.add_gridspec(nrows=1, ncols=1,wspace=0.19, hspace=0.0,left=0.18,right=0.99,top=0.7, bottom=0.15, height_ratios=[1])
ax = fig.add_subplot(gs[0, 0])

ax.yaxis.set_major_locator(MultipleLocator(20))
ax.yaxis.set_minor_locator(MultipleLocator(5))
ax.grid(which='major', axis='y', linestyle='-', linewidth=1, color='k', zorder=-10)
ax.set_axisbelow(True)
ax.set_ylim(*ylim)

x_tick_titles = []
legend_data = {}
plot_index = 0

for id_key, eda_data_i in eda_to_plot:
    title, plot_bool = CCDC_ID_lookup[id_key]
    if plot_bool is False:
        print(f"Skipping {title}")
        continue
    x_tick_titles.append(title)
    plot_index += 1
    current_baseline = 0.0
    # first do the positive values
    for contribution_name, energy_val in eda_data_i.items():
        if energy_val < 0:
            continue
        p = ax.bar(plot_index-2*width/3, energy_val, width/3, bottom=current_baseline, color=colors_map[contribution_name])
        legend_data[contribution_name.replace("and", "and\n")] = p
        current_baseline += energy_val
        if np.abs(energy_val) > 100:
            ax.text(plot_index- 2*width/3,  current_baseline - energy_val/2, f"${energy_val:+3.1f}$", ha="center", color="white", va="center")
        else:        
            ax.text(plot_index-width/2,  current_baseline +  0.05, f"${energy_val:+3.1f}$", ha="center", color=colors_map[contribution_name], va="bottom")
    # now do the negative values
    side_baseline_max = -1
    for contribution_name, energy_val in eda_data_i.items():
        if energy_val >= 0:
            continue
        p = ax.bar(plot_index-width/3, energy_val, width/3, bottom=current_baseline, color=colors_map[contribution_name])
        legend_data[contribution_name.replace("and", "and\n")] = p
        current_baseline += energy_val
        if np.abs(energy_val) > 100:
            ax.text(plot_index-width/3,  current_baseline - energy_val/2, f"${energy_val:+3.1f}$", ha="center", color="white", va="center")
        else: 
            text_ymax = side_baseline_max
            if text_ymax > side_baseline_max:
                text_ymax = side_baseline_max - 5
            if abs(text_ymax%15) < 0.3:
                text_ymax -= 5
            txt = ax.text(plot_index-1.55 * width/3,  text_ymax, f"${energy_val:+3.1f}$", ha="right", color=colors_map[contribution_name], va="top")
            side_baseline_max = side_baseline_max - 5
        

    tot_e = sum(v for v in eda_data_i.values() if isinstance(v, float))
    if tot_e < -25:
        ax.text(plot_index - width/2, -35, f"${tot_e:+3.1f}$", ha="center", va='center')
    else:
        ax.text(plot_index - width/2, -25, f"${tot_e:+3.1f}$", ha="center", va='center')
    
x = np.arange(plot_index)

ax.set_xticks(x + 3*width/4)
ax.set_xlim(np.min(x)-3*width/16, np.max(x)+ 1.5* width)
ax.set_xticklabels(x_tick_titles)
ax.set_xlabel('')
ax.set_ylabel(ylabel, ha="left")
ax.yaxis.set_label_coords(-0.14, 0)

legend_labels, legend_plots = zip(*legend_data.items()) 
plt.legend(legend_plots, legend_labels, loc='lower left', bbox_to_anchor=(-0.135, 1.0), ncol=1, frameon=False, borderaxespad=0)

fig.text(
    0.02, 0.974, "(a)",
    ha='left', va='top',    # align to the top-right
)

fig.text(
    0.575, 0.974, "(b)",
    ha='left', va='top',    # align to the top-right
)

plt.savefig("figure_3_panel_a_moire_eda.pdf")
plt.savefig("figure_3_panel_a_moire_eda.png", dpi=300)

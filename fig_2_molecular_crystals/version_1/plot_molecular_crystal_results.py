import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib import rc

from scipy.constants import physical_constants, N_A, calorie, kilo, micro
E_h, unit, rel_unc = physical_constants["Hartree energy"]
hartree_to_kJmol = E_h * N_A / 1000.0
J_per_kcal = calorie * kilo  
hartree_to_kcalmol = E_h * N_A / J_per_kcal

rc('text', usetex=True)
rc('font', family='serif')  # LaTeX default is Computer Modern
plt.rcParams['font.size'] = 10

## global variables 

data_dir = "03_data/json_data_eda"
frz_data_dir = "03_data/data_frz_correction"

# lookup for each file suffix to tuple of (plotting title, bool to control plotting) 
CCDC_ID_lookup = {"BENZENE"   : ("Benzene", False),
                  "1101021"   : ("Aspirin I", True),
                  "1541529"   : ("Aspirin IV", True), 
                  "1821703"   : ("Aspirin\nTheophylline", True), 
                  "1877787"   : ("Aspirin\nCarbamazepine", True)}


colors = ["#662D91", "#00ADDC", "#F15A22", "#FDB913", "#00A651"]

colors_map = {
    "Dispersion"                         : colors[1],
    "Electrostatics and Pauli Repulsion" : colors[0],
    "Polarization"                       : colors[2],
    "Charge Transfer"                    : colors[3] }

## ploting global vars
width=1.25
ylim = (-45,15)
ylabel = "Cohesive Energy (kcal/mol)"


def load_jsons_from_dir(directory):
    json_files = []

    for entry in os.scandir(directory):
        if entry.is_file() and entry.name.lower().endswith('.json'):
            try:
                with open(entry.path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                json_files.append({
                    "name": entry.name,
                    "data": data,
                })
            except json.JSONDecodeError as e:
                print(f"Skipping {entry.name}: invalid JSON ({e})")
            except OSError as e:
                print(f"Skipping {entry.name}: cannot open file ({e})")

    return json_files

def get_eda_from_json(qcpbc_data):
    title = qcpbc_data["name"].split(".")[0].split("_")[-1].replace("CCDC", "")
    eda_data = {}
    raw_eda_data = qcpbc_data["data"]["eda"]
    # get D3 separate and nfrgm
    nfrgm = 0
    D3_frgm_tot = 0.0
    D3_frz_val = 0.0
    if "fragmo" in qcpbc_data["data"]:
        for key, value in qcpbc_data["data"]["fragmo"].items():
            if key.startswith("frgmt_"):
                energy_components = value["energy_components"]
                nfrgm += 1
                if "empirical_dispersion_correction" in energy_components:
                    D3_frgm_tot += energy_components["empirical_dispersion_correction"]
                elif "d3_correction" in value:
                    D3_frgm_tot += energy_components["d3_correction"]
                else:
                    print("D3 correction not found in fragments")
    if "d3_correction" in qcpbc_data["data"]["scfmi"]["frz"]["energy_components"]:
        D3_frz_val += qcpbc_data["data"]["scfmi"]["frz"]["energy_components"]["d3_correction"]
    else:
        print("D3 correction not found for frozen")
    disp_eda = D3_frz_val - D3_frgm_tot
    eda_data["Dispersion"] =  disp_eda
    if "frozen" in raw_eda_data and "frgm_sum: in raw_eda_data":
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

    eda_data_kcalmol = {k: v * hartree_to_kcalmol/nfrgm if isinstance(v, float) else v for k, v in eda_data.items()}
    title_pretty = CCDC_ID_lookup[title][0].replace("\n","")
    percent_polCT = 100 * (qcpbc_data["data"]["scfmi"]["inter_image_ct"] * hartree_to_kcalmol / nfrgm) / (eda_data_kcalmol["Charge Transfer"]+eda_data_kcalmol["Polarization"])
    iictkcalmol = (qcpbc_data["data"]["scfmi"]["inter_image_ct"] * hartree_to_kcalmol / nfrgm)
    percent_pol = 100 * iictkcalmol / (eda_data_kcalmol["Polarization"] - iictkcalmol)

    frgm_absse_sum = 0.0
    frgm_df_sum = 0.0
    frgm_sum = raw_eda_data["frgm_sum"] 
    frgm_bsse_sum = raw_eda_data["frgm_cp_sum"] 
    try:
        frgm_absse_sum = np.sum(np.loadtxt(f"{frz_data_dir}/CCDC_{title}_absse_corr.txt"));
        frgm_df_sum = np.sum(np.loadtxt(f"{frz_data_dir}/CCDC_{title}_df_corr.txt"));
    except FileNotFoundError:
        frgm_absse_sum = np.sum(np.loadtxt(f"{frz_data_dir}/{title}_absse_corr.txt"));
        frgm_df_sum = np.sum(np.loadtxt(f"{frz_data_dir}/{title}_df_corr.txt"));
    
    df_err = hartree_to_kcalmol * (frgm_sum - frgm_df_sum) / nfrgm
    absse_err = hartree_to_kcalmol * (frgm_df_sum - frgm_absse_sum) / nfrgm
    print(f"{title_pretty} BSSE correction {hartree_to_kcalmol * cp_corr / nfrgm:4.3f} kcal/mol,  DF error {df_err:4.3f} kcal/mol, ABSSE {absse_err:4.3f} kcal/mol")
    frz_corr = df_err + absse_err
    eda_data_kcalmol["Electrostatics and Pauli Repulsion"] += frz_corr

    [print(f'{title_pretty:20} {key:40}: {value:+3.2f} kcal/mol') for key, value in eda_data_kcalmol.items()]
    
    return title, eda_data_kcalmol



all_data = load_jsons_from_dir(data_dir)
eda_to_plot = [get_eda_from_json(datum) for datum in all_data]

fig, ax = plt.subplots(figsize=(6. + 3./4. , 11./4))

ax.yaxis.set_major_locator(MultipleLocator(15))
ax.yaxis.set_minor_locator(MultipleLocator(5))
ax.grid(which='major', axis='y', linestyle='-', linewidth=1, color='k', zorder=-10)
ax.set_axisbelow(True)
ax.set_ylim(*ylim)

renderer = fig.canvas.get_renderer()
inv = ax.transData.inverted()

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
        legend_data[contribution_name] = p
        current_baseline += energy_val
        if np.abs(energy_val) > 6:
            ax.text(plot_index- 2*width/3,  current_baseline - energy_val/2, f"${energy_val:+3.1f}$", ha="center", color="white", va="center")
        else:        
            ax.text(plot_index- 2*width/3,  current_baseline +  1, f"${energy_val:+3.1f}$", ha="center", color=colors_map[contribution_name], va="bottom")
    # now do the negative values
    side_baseline_max = 0.0
    for contribution_name, energy_val in eda_data_i.items():
        if energy_val >= 0:
            continue
        p = ax.bar(plot_index-width/3, energy_val, width/3, bottom=current_baseline, color=colors_map[contribution_name])
        legend_data[contribution_name] = p
        current_baseline += energy_val
        if np.abs(energy_val) > 6:
            ax.text(plot_index-width/3,  current_baseline - energy_val/2, f"${energy_val:+3.1f}$", ha="center", color="white", va="center")
        else: 
            text_ymax = current_baseline + 6
            if text_ymax > side_baseline_max:
                text_ymax = side_baseline_max - 1
            txt = ax.text(plot_index-1.55 * width/3,  text_ymax, f"${energy_val:+3.1f}$", ha="right", color=colors_map[contribution_name], va="top")
            bbox = txt.get_window_extent(renderer=renderer)
            (x0_data, y0_data) = inv.transform((bbox.x0, bbox.y0))
            side_baseline_max = y0_data
        

    tot_e = sum(v for v in eda_data_i.values() if isinstance(v, float))
    ax.text(plot_index-width/3+0*width/6, tot_e - 2.5, f"${tot_e:+3.1f}$", ha="center", va='top')
    
x = np.arange(1, plot_index + 1)
x_ticks_center = x - width/3 - width/6
ax.set_xticks(x_ticks_center)
ax.set_xlim(np.min(x_ticks_center)-width/2, np.max(x_ticks_center)+width/2)
ax.set_xticklabels(x_tick_titles)
ax.set_xlabel('')
ax.set_ylabel(ylabel)

legend_labels, legend_plots = zip(*legend_data.items()) 
plt.legend(legend_plots, legend_labels, loc='lower left', bbox_to_anchor=(0., 0.975), ncol=2, frameon=False)
plt.tight_layout(rect=[0,0,1,1])

plt.savefig("figure_2_molecular_crystals.pdf")
plt.savefig("figure_2_molecular_crystals.png", dpi=300)

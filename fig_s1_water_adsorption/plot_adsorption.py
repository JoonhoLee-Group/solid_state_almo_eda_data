import os
import json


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

def plot_data(ax, data, titles, show_legend):
    
    colors = ["#662D91", "#00ADDC", "#F15A22", "#FDB913", "#00A651"]
    colors_map = {
    "Dispersion" : colors[1],
    "Electrostatics and Pauli Repulsion" : colors[0],
    "Polarization" : colors[2],
    "Charge Transfer" : colors[3],
    "Counterpoise Correction" : "darkgrey"
    }
    
    
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_minor_locator(MultipleLocator(0.5))
    ax.grid(which='major', axis='y', linestyle='-', linewidth=1, color='k', zorder=-10)
    ax.set_axisbelow(True)
    ax.set_ylim(-4.5,1.8)
    
    
    width=1.333
    x = np.arange(len(titles))
    
    ax.set_xticks(x-width/2)
    ax.set_xticklabels(titles, rotation=0)
    ax.set_xlabel('')
    
    legend_labels = []
    legend_plots = []
    
    bottom = np.zeros(len(titles))
    for i, (key, value) in enumerate(data.items()):
        positive_data = np.where(value > 0, value, 0)
        if (np.linalg.norm(positive_data) < 1e-5):
            continue
        p = ax.bar(x-2*width/3, positive_data, width/3, bottom=bottom, color=colors_map[key])
        legend_plots.append(p)
        legend_labels.append(key)
        bottom += positive_data 
        for j, datum in enumerate(positive_data):
            if np.abs(datum) > 0.35:
                ax.text(x[j]-2*width/3,  bottom[j]-positive_data[j]/2, f"${datum:+4.2f}$", ha="center", color="white", va="center")
            else:        
                ax.text(x[j]-1.6 * width/3,  np.round(bottom[j]/2)*2 +  0.1, f"${datum:+4.2f}$", ha="right", color=colors_map[key], va="bottom")
    
    for i, (key, value) in enumerate(data.items()):
        negative_data = np.where(value <= 0, value, 0)
        if (np.linalg.norm(negative_data) < 1e-5):
            continue
        p = ax.bar(x-width/3, negative_data, width/3, bottom=bottom, color=colors_map[key], label = key)
        legend_plots.append(p)
        legend_labels.append(key)
        bottom += negative_data
        for j, datum in enumerate(negative_data):
            if np.abs(datum) > 0.35:
                ax.text(x[j]-width/3,  bottom[j] - negative_data[j]/2, f"${datum:+4.2f}$", ha="center", color="white", va="center")
            else:        
                ax.text(x[j]-1.6 * width/3,  -2.1, f"${datum:+3.1f}$", ha="right", color=colors_map[key], va="top")
    
    for i, tot_e in enumerate(bottom):
        if tot_e > -3.6:
            ax.text(x[i]-width/3+0*width/6, tot_e - 0.1, f"${tot_e:+4.2f}$", ha="center", va="top")
        else:
            ax.text(x[i]-width/3+0*width/6, -4.1, f"${tot_e:+4.2f}$", ha="center", va="top")
    
    
    ax.set_ylabel("Interaction Energy (kcal/mol)")
    
    if show_legend:
        ax.legend(legend_plots, legend_labels, loc='lower left', bbox_to_anchor=(-0.1, -0.4), ncol=2, frameon=False)

def load_jsons_from_dir(directory, suffix):
    json_files = []

    for entry in os.scandir(directory):
        if entry.is_file() and entry.name.lower().endswith(suffix.lower()+'.json'):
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

    if (len(json_files) == 3):
        json_files[1], json_files[2] = json_files[2], json_files[1]
    return json_files

def get_eda_from_json(qcpbc_data, title_key):
    title = qcpbc_data["name"]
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
                elif "d3_correction" in energy_components:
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

    eda_data["Counterpoise Correction"] = -cp_corr 

    eda_data_kcalmol = {k: v * hartree_to_kcalmol if isinstance(v, float) else v for k, v in eda_data.items()}
    title_pretty = next(
    (
        pretty
        for prefix, pretty in title_key.items()
        if title.startswith(prefix + "_")
    ),
    title
    )

    [print(f'{title_pretty:20} {key:40}: {value:+5.3f} kcal/mol') for key, value in eda_data_kcalmol.items()]
    
    return title_pretty, eda_data_kcalmol

def transform_dicts(data):
    term_order = [
        'Dispersion',
        'Electrostatics and Pauli Repulsion',
        'Polarization',
        'Charge Transfer',
    ]

    # names as numpy array
    names = np.array([name for name, _ in data], dtype=object)

    # build dict: term -> numpy array in the same order as names
    term_dict = {}
    for term in term_order:
        term_dict[term] = np.array(
            [terms[term] for _, terms in data],
            dtype=float
        )

    return names, term_dict

if __name__ == "__main__":
  
    #file_to_title = {"adsorption_graphene_H2O.json":"graphene", "adsorption_hBN_H2O_I.json":"hBN H down", "adsorption_hBN_H2O_II.json":"hBN H up" } 
    file_to_title = {"adsorption_graphene_H2O":"graphene", "adsorption_hBN_H2O_I":"hBN-I", "adsorption_hBN_H2O_II":"hBN-II" } 
    
    fig = plt.figure(figsize=(6.75,4.00))
    gs = fig.add_gridspec(nrows=2, ncols=3,wspace=0.05, hspace=0.2,
                          left=0.1,right=0.9875,top=0.9, bottom=0.20, 
                          height_ratios=[1/3, 1],
                          width_ratios=[1, 1, 1/3])
    
    ax_def2TZVP  = fig.add_subplot(gs[1, 0])
    ax_def2TZVPD = fig.add_subplot(gs[1, 1])
    ax_def2QZVPD = fig.add_subplot(gs[1, 2])
    
    eda_data_tzvp = [get_eda_from_json(json_i, file_to_title) for json_i in load_jsons_from_dir("03_data", "def2_TZVP")]
    tzvp_titles, eda_tzvp = transform_dicts(eda_data_tzvp)
    
    eda_data_tzvpd = [get_eda_from_json(json_i, file_to_title) for json_i in load_jsons_from_dir("03_data", "def2_TZVPD")]
    tzvpd_titles, eda_tzvpd = transform_dicts(eda_data_tzvpd)
    
    eda_data_qzvpd = [get_eda_from_json(json_i, file_to_title) for json_i in load_jsons_from_dir("03_data", "def2_QZVPD")]
    qzvpd_titles, eda_qzvpd = transform_dicts(eda_data_qzvpd)

    plot_data(ax_def2TZVP, eda_tzvp, tzvp_titles, True)
    plot_data(ax_def2TZVPD, eda_tzvpd, tzvpd_titles, False)
    plot_data(ax_def2QZVPD, eda_qzvpd, qzvpd_titles, False)

    ax_def2TZVPD.set_ylabel(None)
    ax_def2TZVPD.set_yticklabels([])
    ax_def2QZVPD.set_ylabel(None)
    ax_def2QZVPD.set_yticklabels([])
    
    
    fig.text(50/675, 375/400, "(a) graphene", ha="left", va="bottom")
    fig.text((50 + 206)/675, 375/400, "(b) hBN-I", ha="left", va="bottom")
    fig.text((50 + 206 * 2)/675, 375/400, "(c) hBN-II", ha="left", va="bottom")
    fig.text( 50/675, 274/400, "(d) def2-TZVP", ha="left", va="bottom")
    fig.text(317/675, 274/400, "(e) def2-TZVPD", ha="left", va="bottom")
    fig.text(575/675, 274/400, "(f) def2-QZVPD", ha="left", va="bottom")
    plt.savefig(f"figure_s1_water_adsorption.pdf")
    plt.savefig(f"figure_s1_water_adsorption.png")

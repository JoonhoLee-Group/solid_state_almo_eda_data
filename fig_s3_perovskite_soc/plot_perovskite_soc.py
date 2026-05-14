import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib import rc
import matplotlib as mpl

import numpy as np

rc('font', family='serif')  # LaTeX default is Computer Modern
plt.rcParams['font.size'] = 10
mpl.rcParams["text.usetex"] = True          # make sure TeX rendering is off
mpl.rcParams["mathtext.fontset"] = "cm"      # Computer Modern, LaTeX-likevmpl.rcParams["font.family"] = "serif"        # use a serif main font


def argmax_over_index_ranges(y, index_ranges):
    candidate_indices = []

    for start, end in index_ranges:
        if start > end:
            start, end = end, start

        candidate_indices.extend(range(start, end + 1))

    candidate_indices = np.array(candidate_indices)

    local_best = np.argmax(y[candidate_indices])
    return candidate_indices[local_best]

def plot_bands(ax, data_name, homo_idx, plot_kwargs, vbm_marker="x"):
    
    data = np.loadtxt(data_name)

    bands = []
    current = []

    with open(data_name) as f:
        for line in f:
            if line.strip() == "":
                if current:
                    bands.append(np.array(current))
                    current = []
            else:
                current.append([float(x) for x in line.split()])
    # append last band
    if current:
        bands.append(np.array(current))
        
    # 1D array of k-values
    k = bands[0][:, 0]
    # 2D array of energies: shape (n_bands, n_kpoints)
    bands = np.array([band[:, 1] for band in bands])
    bands = np.reshape(data[:, 1], (-1, len(k)))
    bands_to_plot = np.arange(homo_idx-50, homo_idx+20)
    labels = [r"$\Gamma$", r"$C|C_2$ $Y_2$", "", r"$\Gamma$", r"$M_2$ $D|D_2$", "", r"$A$", r"$\Gamma|L_2$", r"$\Gamma$", r"$V_2$"]
    kpts = [0, 30, 32, 62, 92, 93, 124, 128, 150, 171]
  
    # cut out D2-A-Gamma-L2 path 
    bands = bands[:,kpts[5]:kpts[8]+1]
    labels= ["$D_2$", "$A$", r"$\Gamma$", "$L_2$"]
    k= np.array(k[kpts[5]:kpts[8]+1]) - kpts[5]
    kpts= np.array(kpts[5:8+1]) - kpts[5]
    bands[:,kpts[2]:kpts[3]] =  bands[:,kpts[2]:kpts[3]][:,::-1]
    bands = bands[:,:-2]
    k = k[:-2]
    kpts[-1] -= 2
    
    ax.set_xticks(k[kpts])
    ax.set_xticklabels(labels)
    [ax.axvline(x=ki, color='gray', linewidth=1) for ki in k[kpts]]

    vbm_index_ranges = [(20, 40)]  # edit these directly
    
    vbm_idx = argmax_over_index_ranges(bands[homo_idx-1, :], vbm_index_ranges)
    vbmm1_idx = argmax_over_index_ranges(bands[homo_idx-2, :], vbm_index_ranges)
    vbmm2_idx = argmax_over_index_ranges(bands[homo_idx-3, :], vbm_index_ranges)

    gap = np.min(bands[homo_idx, :]) - np.max(bands[homo_idx-1, :])
    cbm_idx = np.argmin(bands[homo_idx,:])
    vbm_split = bands[homo_idx-1, vbm_idx] - bands[homo_idx-2, vbm_idx]
    cbm_split = bands[homo_idx+1, cbm_idx] - bands[homo_idx, cbm_idx]
    vbm = bands[homo_idx-1, vbm_idx]
    vbmm1 = bands[homo_idx-2, vbmm1_idx]
    vbmm2 = bands[homo_idx-3, vbmm2_idx]
    cbm = bands[homo_idx, cbm_idx]
    for band in bands_to_plot:
        ax.plot(k, bands[band, :], **plot_kwargs) 
    
    ax.scatter(k[cbm_idx],   bands[homo_idx, cbm_idx],     color = plot_kwargs["color"], s=15, marker=vbm_marker)
    ax.scatter(k[vbm_idx],   bands[homo_idx-1, vbm_idx],   color = plot_kwargs["color"], s=15, marker=vbm_marker) if vbm > 1.24 else None
    ax.scatter(k[vbmm1_idx], bands[homo_idx-2, vbmm1_idx], color = plot_kwargs["color"], s=15, marker=vbm_marker) if vbmm1 > 1.24 else None
    ax.scatter(k[vbmm2_idx], bands[homo_idx-3, vbmm2_idx], color = plot_kwargs["color"], s=15, marker=vbm_marker) if vbmm2 > 1.24 else None
    ax.set_xlim(min(k), max(k))
    return gap, vbm_split, cbm_split, vbmm2, vbmm1, vbm, cbm

fig = plt.figure(figsize=(6.75, 2.4))
gs = GridSpec(1, 2, figure=fig, left=0.1, right=0.95,  wspace=0.2, hspace=0.4, bottom=0.1, top=0.9)

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])

[ axi.set_ylim(0.75,5.75) for axi in [ax1, ax2]]

rscf_style = {"linewidth":1, "alpha":0.5, "color":'blue', 'linestyle':'dashed'}
soc_style = {"linewidth":1, "alpha":0.5, "color":'red'}
text_style = {"size":10}

ax1.set_ylabel(r"$E$ (eV)")
ax2.set_ylabel(r"$E$ (eV)")
ax1.set_title(r"1_Li" )
ax2.set_title(r"1_Na" )

gap_Li_no  = plot_bands(ax1, "03_data/perovskite_1_Li_noSOC_18175164_bands_soc.dat.gnu", int(440/2), rscf_style, "o")
gap_Li_soc = plot_bands(ax1, "03_data/perovskite_1_Li_SOC_18175163_bands_soc.dat.gnu",     440,        soc_style, "x")

Li_type_I_no = gap_Li_no[-1] - gap_Li_no[-3]
Li_type_I_soc = gap_Li_soc[-1] - gap_Li_soc[-4]
Li_type_II_no = gap_Li_no[-1] - gap_Li_no[-2]
Li_type_II_soc = gap_Li_soc[-1] - gap_Li_soc[-2]

print("1_Li SOC info")
print(f"Type_I Gap PBE:      {Li_type_I_no:6.5f} eV")
print(f"Type_I Gap PBE+SOC:  {Li_type_I_soc:6.5f} eV")
print(f"Type_II Gap PBE:     {Li_type_II_no:6.5f} eV")
print(f"Type_II Gap PBE+SOC: {Li_type_II_soc:6.5f} eV")

print(f"delta gap I: {(Li_type_I_soc - Li_type_I_no):+8.7f}$ eV")
print(rf"delta gap II: {(Li_type_II_soc - Li_type_II_no):+8.7f}$ eV")

ax1.text(
    ax1.get_xlim()[0] + 0.05, 3.25 + 0.5,
    rf"$\Delta E_\mathrm{{g}}^\mathrm{{I}} = {(Li_type_I_soc - Li_type_I_no):+4.3f}$ eV",
    ha="left", va="top", **text_style
)
ax1.text(
    ax1.get_xlim()[0] + 0.05, 2.5 + 0.5,
    rf"$\Delta E_\mathrm{{g}}^\mathrm{{II}} = {(Li_type_II_soc - Li_type_II_no):+4.3f}$ eV",
    ha="left", va="top", **text_style
)
 
gap_Na_no = plot_bands(ax2,   "03_data/perovskite_1_Na_noSOC_18192437_bands_soc.dat.gnu",    int(464/2), rscf_style, "o")
gap_Na_soc  = plot_bands(ax2, "03_data/perovskite_1_Na_SOC_18175165_bands_soc.dat.gnu",    464,        soc_style, "x")

Na_type_I_no = gap_Na_no[-1] - gap_Na_no[-2]
Na_type_I_soc = gap_Na_soc[-1] - gap_Na_soc[-2]
Na_type_II_no = gap_Na_no[-1] - gap_Na_no[-3]
Na_type_II_soc = gap_Na_soc[-1] - gap_Na_soc[-4]

ax2.text(
    ax2.get_xlim()[0] + 0.05, 3.25 + 0.5,
    rf"$\Delta E_\mathrm{{g}}^\mathrm{{I}} = {Na_type_I_soc - Na_type_I_no:+4.3f}$ eV",
    ha="left", va="top", **text_style
)
ax2.text(
    ax2.get_xlim()[0] + 0.05, 2.5 + 0.5,
    rf"$\Delta E_\mathrm{{g}}^\mathrm{{II}} = {Na_type_II_soc - Na_type_II_no:+4.3f}$ eV",
    ha="left", va="top", **text_style
)

print("1_Na SOC info")
print(f"Type_I Gap PBE:      {Na_type_I_no:6.5f} eV")
print(f"Type_I Gap PBE+SOC:  {Na_type_I_soc:6.5f} eV")
print(f"Type_II Gap PBE:     {Na_type_II_no:6.5f} eV")
print(f"Type_II Gap PBE+SOC: {Na_type_II_soc:6.5f} eV")
print(f"delta gap I: {Na_type_I_soc - Na_type_I_no:+8.7f}$ eV")
print(rf"delta gap II: {Na_type_II_soc - Na_type_II_no:+8.7f}$ eV")

fig.align_ylabels()

plt.savefig("fig_s3_perovskite_soc.pdf")
plt.savefig("fig_s3_perovskite_soc.png")

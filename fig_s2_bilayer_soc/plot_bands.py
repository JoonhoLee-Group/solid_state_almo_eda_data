import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib import rc
import matplotlib as mpl

import numpy as np

rc('font', family='serif')  # LaTeX default is Computer Modern
plt.rcParams['font.size'] = 10
mpl.rcParams["text.usetex"] = False          # make sure TeX rendering is off
mpl.rcParams["mathtext.fontset"] = "cm"      # Computer Modern, LaTeX-likevmpl.rcParams["font.family"] = "serif"        # use a serif main font



# load data
def plot_bands(ax, data_name, homo_idx, plot_kwargs):
    
    data = np.loadtxt(data_name)
    k = np.unique(data[:, 0])

    kpts = [0, 14, 22, 39]
    labels = [r'$\Gamma$', r'$M$', r'$K$', r'$\Gamma$']
    #for kspecial in kpts:
    #   ax.axvline(k[kspecial], color='gray', linestyle='--', linewidth=0.8)
    ax.set_xticks(k[kpts])
    ax.set_xticklabels(labels)

    bands = np.reshape(data[:, 1], (-1, len(k)))
    bands_to_plot = np.arange(homo_idx-10, homo_idx+10)
    for band in bands_to_plot:
        ax.plot(k, bands[band, :], **plot_kwargs) 
    gap = np.min(bands[homo_idx, :]) - np.max(bands[homo_idx-1, :])
    vbm_idx = np.argmax(bands[homo_idx-1,:])
    cbm_idx = np.argmin(bands[homo_idx,:])
    #vbm_idx = 22
    #cbm_idx = 22
    vbm_split = bands[homo_idx-1, vbm_idx] - bands[homo_idx-2, vbm_idx]
    cbm_split = bands[homo_idx+1, cbm_idx] - bands[homo_idx, cbm_idx]
    vbm = bands[homo_idx-1, vbm_idx]
    cbm = bands[homo_idx, cbm_idx]
    print(f"{data_name}: gap: {gap:3.2f} eV")
    ax.set_xlim(min(k), max(k))
    return gap, vbm_split, cbm_split, vbm, cbm

# Create the figure: 6 inches wide, 4 inches tall
fig = plt.figure(figsize=(6.75, 5))
gs = GridSpec(2, 4, figure=fig, left=0.1, right=0.975,  wspace=0.30, hspace=0.25, bottom=0.05, top=0.95)

# Create 6 axes in the first 6 grid cells (row-major order)
ax1 = fig.add_subplot(gs[0, 0])
ax7 = fig.add_subplot(gs[0, 1],sharex=ax1)
ax2 = fig.add_subplot(gs[0, 2],sharex=ax1)
ax8 = fig.add_subplot(gs[0, 3],sharex=ax1)

ax3 = fig.add_subplot(gs[1, 0],sharex=ax1)
ax4 = fig.add_subplot(gs[1, 1],sharex=ax1)
ax5 = fig.add_subplot(gs[1, 2],sharex=ax1)
ax6 = fig.add_subplot(gs[1, 3],sharex=ax1)

[ axi.set_ylim(-3.5,1.5) for axi in [ax1, ax2, ax7, ax8]]
[ axi.set_ylim(0,5) for axi in [ax3, ax4, ax5, ax6]]

rscf_style = {"linewidth":1, "alpha":0.5, "color":'blue', 'linestyle':'dashed'}
soc_style = {"linewidth":1, "alpha":0.5, "color":'red'}
text_style = {"size":10}

ax1.set_ylabel("Energy (eV)")
ax3.set_ylabel("Energy (eV)")

ax1.set_title(r"MoS$_2$ (geo:$AB_\mathrm{Se}$)" )
gap_mos2_no  = plot_bands(ax1, '03_data/QE_scf_fixed/MoS2_geom_ABSe_17038230_bands.dat.gnu',   int(26/2), rscf_style)
gap_mos2_soc = plot_bands(ax1, '03_data/QE_scf_soc/MoS2_geom_ABSe_17047139_bands_soc.dat.gnu', 26,   soc_style)
ax1.text(
    0.05, -1.45,
    rf"$E_\mathrm{{cbm}}^\mathrm{{SOC}} = {gap_mos2_soc[4]:4.3f}$ eV",
    ha="left", va="top", **text_style
)
ax1.text(
    0.05, -2,
    rf"$E_\mathrm{{cbm}}^\mathrm{{PBE}} = {gap_mos2_no[4]:4.3f}$ eV",
    ha="left", va="top", **text_style
)


ax2.set_title(r"WSe$_2$ (geo:$AB_\mathrm{Se}$)" )
gap_wse2_no  = plot_bands(ax2,'03_data/QE_scf_fixed/WSe2_geom_ABSe_17038259_bands.dat.gnu' ,   int(46/2), rscf_style)
gap_wse2_soc = plot_bands(ax2,'03_data/QE_scf_soc/WSe2_geom_ABSe_17038334_bands_soc.dat.gnu'   , 46,   soc_style)
ax2.text(
    0.05, 0.1,
    rf"$E_\mathrm{{vbm}}^\mathrm{{SOC}} = {gap_wse2_soc[3]:4.3f}$ eV",
    ha="left", va="top", **text_style
)
ax2.text(
    0.05, -0.45,
    rf"$E_\mathrm{{vbm}}^\mathrm{{PBE}} = {gap_wse2_no[3]:4.3f}$ eV",
    ha="left", va="top", **text_style
)



ax7.set_title(r"MoS$_2$ (geo:opt)" )
gap_mos2_opt_no  = plot_bands(ax7, '03_data/QE_scf_fixed/MoS2_geom_opt_17055963_bands.dat.gnu',   int(26/2), rscf_style)
gap_mos2_opt_soc = plot_bands(ax7, '03_data/QE_scf_soc/MoS2_geom_opt_17055770_bands_soc.dat.gnu', 26,   soc_style)

ax7.text(
    0.05, -1.45,
    rf"$E_\mathrm{{cbm}}^\mathrm{{SOC}} = {gap_mos2_opt_soc[4]:4.3f}$ eV",
    ha="left", va="top", **text_style
)
ax7.text(
    0.05, -2,
    rf"$E_\mathrm{{cbm}}^\mathrm{{PBE}} = {gap_mos2_opt_no[4]:4.3f}$ eV",
    ha="left", va="top", **text_style
)


ax8.set_title(r"WSe$_2$ (geo:opt)" )
gap_wse2_opt_no  = plot_bands(ax8,'03_data/QE_scf_fixed/WSe2_geom_opt_17055980_bands.dat.gnu' ,   int(46/2), rscf_style)
gap_wse2_opt_soc = plot_bands(ax8,'03_data/QE_scf_soc/WSe2_geom_opt_17055801_bands_soc.dat.gnu'   , 46,   soc_style)

ax8.text(
    0.05, 0.1,
    rf"$E_\mathrm{{vbm}}^\mathrm{{SOC}} = {gap_wse2_opt_soc[3]:4.3f}$ eV",
    ha="left", va="top", **text_style
)
ax8.text(
    0.05, -0.45,
    rf"$E_\mathrm{{vbm}}^\mathrm{{PBE}} = {gap_wse2_opt_no[3]:4.3f}$ eV",
    ha="left", va="top", **text_style
)

strain_corr_soc = (gap_wse2_soc[3] - gap_wse2_opt_soc[3]) + (gap_mos2_opt_soc[4] - gap_mos2_soc[4])
strain_corr_no = (gap_wse2_no[3] - gap_wse2_opt_no[3]) + (gap_mos2_opt_no[4] - gap_mos2_no[4])
print("SOC strain corr: ", strain_corr_soc)
print("no SOC strain corr: ", strain_corr_no)


"""
Below are the bilayer stackings
"""

ax3.set_title("$AA$")
gap_aa_no  = plot_bands(ax3, '03_data/QE_scf_fixed/MoS2WSe2_AA_17026673_bands.dat.gnu',   int(72/2), rscf_style)
gap_aa_soc = plot_bands(ax3, '03_data/QE_scf_soc/MoS2WSe2_AA_17027330_bands_soc.dat.gnu', 72,   soc_style)
#ax3.text(0.05, 2.5, rf"$\Delta^\textnormal{{soc}}_\textnormal{{vbm}} = {gap_aa_soc[1]:3.2f}$ eV", ha="left", va="center")
ax3.text(0.05, 2.45, rf"$\Delta E_g = {(gap_aa_soc[0] - gap_aa_no[0]):4.3f}$ eV", ha="left", va="center", **text_style)



ax4.set_title("$AB_\\mathrm{Se}$")
gap_abse_no  = plot_bands(ax4, '03_data/QE_scf_fixed/MoS2WSe2_ABSe_17029695_bands.dat.gnu',   int(72/2), rscf_style)
gap_abse_soc = plot_bands(ax4, '03_data/QE_scf_soc/MoS2WSe2_ABSe_17038172_bands_soc.dat.gnu', 72,   soc_style)
#ax4.text(0.05, 2.5, rf"$\Delta^\textnormal{{soc}}_\textnormal{{vbm}} = {gap_abse_soc[1]:3.2f}$ eV", ha="left", va="center")
ax4.text(0.05, 2.45, rf"$\Delta E_g = {(gap_abse_soc[0] - gap_abse_no[0]):4.3f}$ eV", ha="left", va="center", **text_style)

ax5.set_title("BR")
gap_br_no  = plot_bands(ax5, '03_data/QE_scf_fixed/MoS2WSe2_BR_17038117_bands.dat.gnu',   int(72/2), rscf_style)
gap_br_soc = plot_bands(ax5, '03_data/QE_scf_soc/MoS2WSe2_BR_17050825_bands.dat.gnu', 72,   soc_style)
#ax5.text(0.05, 2.5, rf"$\Delta^\textnormal{{soc}}_\textnormal{{vbm}} = {gap_br_soc[1]:3.2f}$ eV", ha="left", va="center")
ax5.text(0.05, 2.45, rf"$\Delta E_g = {(gap_br_soc[0] - gap_br_no[0]):4.3f}$ eV", ha="left", va="center", **text_style)

ax6.set_title("$AB_\\mathrm{W}$")
gap_abw_no  = plot_bands(ax6, '03_data/QE_scf_fixed/MoS2WSe2_ABW_17038100_bands.dat.gnu',   int(72/2), rscf_style)
gap_abw_soc = plot_bands(ax6, '03_data/QE_scf_soc/MoS2WSe2_ABW_17038174_bands.dat.gnu', 72,   soc_style)
#ax6.text(0.05, 2.5, rf"$\Delta^\textnormal{{soc}}_\textnormal{{vbm}} = {gap_abw_soc[1]:3.2f}$ eV", ha="left", va="center")
ax6.text(0.05, 2.45, rf"$\Delta E_g = {(gap_abw_soc[0] - gap_abw_no[0]):4.3f}$ eV", ha="left", va="center",**text_style)
fig.align_ylabels()

fmt_string = "{title_1} & {gap_1:3.2f} & {corr_1:3.2}"
print(fmt_string.format(title_1="AA  ", gap_1=gap_aa_soc[0],   corr_1=gap_aa_soc[0]+strain_corr_soc))
print(fmt_string.format(title_1="ABSe", gap_1=gap_abse_soc[0], corr_1=gap_abse_soc[0]+strain_corr_soc))
print(fmt_string.format(title_1="BR  ", gap_1=gap_br_soc[0],   corr_1=gap_br_soc[0]+strain_corr_soc))
print(fmt_string.format(title_1="ABW ", gap_1=gap_abw_soc[0],  corr_1=gap_abw_soc[0]+strain_corr_soc))


plt.savefig("figure_s2_bilayer_soc.pdf")
plt.savefig("figure_s2_bilayer_soc.png")

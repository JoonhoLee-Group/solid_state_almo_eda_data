This repository contains scripts and data supporting the manuscript

> * Chemical Origins of Non-Bonded Interactions Within and Between Solids* 

## Directory Structure

Figures 2-4 were revised, so their directories hold two sets of data:

- `version_1/`: data from the original submission.
- `version_2/`: data from the revision, which the current figure scripts read.

Directories from the original submission (and each `version_1/`) mostly follow
the same layout:

- `01_inputs/`: Q-Chem, QC-PBC, and Quantum Espresso input files.
- `02_outputs/`: Raw output files from calculations.
- `03_data/`: Parsed data used directly by plotting scripts.
- `plot_*.py`, `make_*.py` or `gen_*.py`: Figure- and table-generation scripts.

The `version_2/` directories keep each input next to its output, with the parsed
data alongside (`json_data/`, `json_data_eda/` or `extracted_data.txt`).

Top-level directories:

- `fig_2_molecular_crystals/`: Molecular crystal EDA and Figure 2.
  - `version_2/plot_molecular_crystal_results.py`: Figure 2. It reads the periodic
    (QC-PBC) EDA in `version_2/revision_qcpbc/extracted_data.txt` and the molecular
    dimer (Q-Chem) EDA in `version_2/revision_qchem/extracted_data.txt`; the raw
    outputs are in the per-crystal subdirectories.
  - `version_1/`: original-submission data and plotting script.
- `fig_3_twisted_bilayers/`: MoS2/WSe2 twisted bilayer EDA and band data, and
  Figure 3.
  - `make_moire_eda_figure_v2.py`: Figure 3 (`figure_3_twisted_bilayers_v2.pdf`).
  - `plot_moire_stackings_eda.py`: Figure 3 panel (a)
    (`figure_3_panel_a_moire_eda.pdf`).
  - `make_moire_eda_figure.py`: an alternative layout of the same figure, also
    imported by the v2 script.
  - `config_moire_eda.py`, `eda_helpers.py`, `bandplot_helpers.py`: shared settings
    and helper modules.
  - `version_2/qcpbc_771_kmesh/grid_sg_1_solv/`: 7x7x1 k-mesh EDA for each stacking
    and the MoS2 and WSe2 monolayers, with parsed `json_data/`.
  - `version_2/qcpbc_771_kpath/`: EDA along the 48-point k-path (`output_files/`,
    parsed into `json_data/<stacking>_data/`, k-points in `k_path_full.txt`).
  - `version_2/qcpbc_661_kmesh/`: 6x6x1 k-mesh EDA for the ABSe stacking.
  - `version_1/`: original-submission inputs, outputs, and data.
- `fig_4_perovskite_heterostructures/`: 1_Li/1_Na perovskite heterostructure EDA,
  Mulliken data, and Figure 4.
  - `plot_perovskite_data.py`: Figure 4. It reads
    `version_2/json_data_eda/perovskite_{Liexpt,Naexpt}.json` by default; pass
    `--data-root version_1/03_data` to plot the original-submission data.
  - `version_2/make_mulliken_table.py`: Table S6, from the Mulliken table in the
    same JSON files.
  - `version_2/{Li,Na}_perovskite/`: revision inputs and outputs.
  - `version_1/`: original-submission inputs, outputs, and data.
- `fig_s1_water_adsorption/`: Water adsorption EDA data and Figure S1 plotting
  script.
- `fig_s2_bilayer_soc/`: Bilayer band structures with and without SOC and
  Figure S2 plotting script.
- `fig_s3_perovskite_soc/`: Perovskite band structures with and without SOC and
  Figure S3 plotting script.
- `tab_s1_eda_orbs/`: Table S1, EDA orbital energies from three orbital-energy
  methods. `make_eda_orbital_energy_table.py` reads `json_data/`; each JSON's
  `source` field names the output file it was extracted from.
- `tab_s2_noble_gas_model/`: Table S2, noble-gas model inputs, outputs, JSON data,
  and table-generation script (`gen_tab_s1_noble_gas_comparison.py`).
- `v1_tab_s3/`: Dimer EDA outputs (PBE) from the original submission, where they
  were the data for Table S2.

## Requirements

The plotting scripts expect Python 3 with:

- `numpy`
- `scipy`
- `matplotlib`

Several scripts enable LaTeX rendering through Matplotlib, so a working LaTeX
installation is required for exact reproduction. 

Most scripts use relative paths, so run each one from the directory that holds it:

- `fig_2_molecular_crystals/version_1/` and `fig_2_molecular_crystals/version_2/`
  for the two Figure 2 scripts.
- `fig_3_twisted_bilayers/` for the Figure 3 scripts (they read `version_2/...`).
- `fig_s1_water_adsorption/`, `fig_s2_bilayer_soc/`, `fig_s3_perovskite_soc/` and
  `tab_s2_noble_gas_model/` for their scripts (they read `03_data/...`).

`plot_perovskite_data.py`, `make_mulliken_table.py` and
`make_eda_orbital_energy_table.py` locate their data relative to the script and can
be run from anywhere.

## Notes 

Table S3 compares the dispersion energy of crystalline benzene from different
dispersion treatments. It was compiled without additional scripts from the DISP
term (kJ/mol per cell, divided by 4.184 and by the 4 molecules in the cell) of the
following files in `fig_2_molecular_crystals/version_2/revision_qcpbc/benzene/`:

- B97M-D4 empirical: `benzene_def2_tzvp_B97MV_46874555.out`
- B97M-D4 monomer (revPBE): `benzene_def2_tzvp_cls_disp_b97md4_66963806.out`
- B97M-V monomer (revPBE): `benzene_def2_tzvp_cls_disp_b97mv_66963867.out`
- B97M-D4 ortho (revPBE): `benzene_def2_tzvp_B97MV_46880920.out`
- B97M-V ortho (revPBE): `benzene_def2_tzvp_B97MV_46329804.out`

The PBE-D3 empirical value is the D3 correction of the crystal minus that of the
four isolated molecules, from
`fig_2_molecular_crystals/version_1/02_outputs/qcpbc_output_eda/benzene_def2_tzvp_57276798.out`.

The data for Table S4 is collated alongside the molecular crystal plot in
`fig_2_molecular_crystals/version_2/`; `plot_molecular_crystal_results.py` prints
every plotted value.

The data for Table S5 is compiled from the following files in
`fig_3_twisted_bilayers/version_2/` without additional scripts:

- `qcpbc_661_kmesh/MoS2WSe2_ABSe_eda_55709035.out`
- `qcpbc_771_kmesh/grid_sg_1_solv/MoS2WSe2_ABSe_eda_53814519.out`

Table S6 is generated by
`fig_4_perovskite_heterostructures/version_2/make_mulliken_table.py`.

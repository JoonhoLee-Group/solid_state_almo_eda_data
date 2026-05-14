#!/usr/bin/env python3
import json
import os
import numpy as np

from scipy.constants import physical_constants, N_A, calorie, kilo, micro
E_h, unit, rel_unc = physical_constants["Hartree energy"]
hartree_to_kJmol = E_h * N_A / 1000.0
J_per_kcal = calorie * kilo  
hartree_to_kcalmol = E_h * N_A / J_per_kcal
print(hartree_to_kJmol)
print(hartree_to_kcalmol)

# Example parameter lists – replace with what you need
lattice_a = [5.75]
ksizes = [1,2,3,4]

lattice_a = np.arange(5.,7.2,1.0)
ksizes = [1,2,3]

base_dir = "03_data/json_molecular"
base_dir_bands = "03_data/json_bulk"  
max_diff = 0
max_diff_band = 0

for a_val in lattice_a:
    for sc_val in ksizes:
        filename = f"Ne2_lattice_const_{a_val:3.2f}_{sc_val:d}_kmesh.json"

        filepath = os.path.join(base_dir, filename)

        if not os.path.isfile(filepath):
            print(f"Warning: file not found: {filepath}")
            continue

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)['scfmi']
        

        lattice_const = np.sqrt(2) * a_val
        frz_energy = None
        inter_image_ct = None
        band_guess_scfmi = None
        guess_from_band = None
        cohesive_scfmi = None

        try:
            frz_energy = data['frz_energy']
            inter_image_ct = data['inter_image_ct']
            band_guess_scfmi = data['band_scfmi_guess']['energy']
            guess_from_band = data['scfmi_cohesive_guess_en']
        except KeyError:
            print("data not parsable for ", filepath)

        if 'energy' in data:
            cohesive_scfmi = data['energy']
        
        filename = f"Ne2_lattice_const_{a_val:3.2f}_{sc_val:d}_sc.json"

        filepath = os.path.join(base_dir, filename)

        if not os.path.isfile(filepath):
            print(f"Warning: file not found: {filepath}")
            continue

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)['scfmi']
        
        filepath_bands = os.path.join(base_dir_bands, filename)
        pol_band_sc = None
        if os.path.isfile(filepath_bands):
            with open(filepath_bands, "r", encoding="utf-8") as f2:
                pol_band_sc = json.load(f2)['scfmi']['energy']
        
        supercell_frz = None
        supercell_cohesive_scfmi = None

        if 'energy' in data:
            supercell_cohesive_scfmi = data['energy']
        if 'frz_energy' in data:
            supercell_frz = data['frz_energy']
        
        E_pol_co_sc    = None
        E_pol_co_kpt   = None 
        E_pol_band_kpt = None 
        E_pol_band_sc = None 
        
        # if supercell_frz is not None and supercell_cohesive_scfmi is not None:
        #     E_pol_co_sc = (supercell_cohesive_scfmi - supercell_frz) * hartree_to_kcalmol / (sc_val ** 3)
        # if cohesive_scfmi is not None and frz_energy is not None:
        #     E_pol_co_kpt = (cohesive_scfmi - frz_energy) * hartree_to_kcalmol
        # if band_guess_scfmi is not None and frz_energy is not None:
        #     E_pol_band_kpt = (band_guess_scfmi - frz_energy) * hartree_to_kcalmol
        
        if supercell_frz is not None and supercell_cohesive_scfmi is not None:
            E_pol_co_sc = (supercell_cohesive_scfmi) / (sc_val ** 3)
        if cohesive_scfmi is not None and frz_energy is not None:
            E_pol_co_kpt = (cohesive_scfmi)
        if band_guess_scfmi is not None and frz_energy is not None:
            E_pol_band_kpt = (band_guess_scfmi) 
        if pol_band_sc is not None:
            E_pol_band_sc = pol_band_sc / (sc_val ** 3)
        
        def format_none_or_e(val):
            latex_sci = lambda x: (lambda m,e: rf"{float(m):6.5f} \times 10^{{{int(e)}}}")(*"{:e}".format(x).split("e"))
            if val is None:
                return "-"
            else:
                return f"{val:+14.10f}"
                #return f"{latex_sci(val)}"
        def latex_bold_agreeing_digits(x, ref, fmt="{:+14.10f}"):
            """
            Return a LaTeX string for x where digits that agree with ref
            (under the same formatting) are wrapped in \\mathbf{}.
            Agreement stops at the first differing digit.
            Non-digit characters (sign, decimal point, etc.) are left as-is.
            """
            if x is None:
                return  "-"
            return fmt.format(x)
            sx = fmt.format(x)
            sr = fmt.format(ref)
            
            # Find how many leading digits agree
            bold_digits = []
            i = 0
            mismatch = False
            
            for cx, cr in zip(sx, sr):
                if not cx.isdigit():
                    # Non-digit: just copy; doesn't affect the agreement run
                    bold_digits.append(cx)
                    i += 1
                    continue
            
                if mismatch or cx != cr:
                    mismatch = True
                    break
                else:
                    bold_digits.append(cx)
                    i += 1
            
            # Bold part is sx[:i], rest is sx[i:]
            bold_part = "".join(bold_digits)
            rest_part = sx[i:]
            
            # Wrap only the bold_part in \mathbf{}
            if bold_part:
                return r"\mathbf{" + bold_part + "}" + rest_part
            else:
                return sx 

        #print(f"${sc_val:d} \\times {sc_val:d} \\times {sc_val:d} $ & ${a_val:3.2f}\\times \\sqrt{{2}}$ & ${format_none_or_e(E_pol_co_sc)}$ & ${format_none_or_e(E_pol_co_kpt)}$ & ${format_none_or_e(E_pol_band_kpt)}$ \\\\")
        print(f" ${a_val:3.2f}$ & ${sc_val:d} \\times {sc_val:d} \\times {sc_val:d}$ & ${format_none_or_e(E_pol_co_sc)}$ & ${latex_bold_agreeing_digits(E_pol_co_kpt, E_pol_co_sc)}$ & ${latex_bold_agreeing_digits(E_pol_band_kpt, E_pol_co_sc)}$ & ${latex_bold_agreeing_digits(E_pol_band_sc, E_pol_band_kpt)}$\\\\")
        if E_pol_co_kpt is not None and E_pol_co_sc is not None:
            diff = abs(E_pol_co_sc-E_pol_co_kpt)
            #print(f"diff = {diff:3.2f} microHa")
            if diff > max_diff:
                max_diff = diff
        if E_pol_band_kpt is not None and E_pol_band_sc is not None:
            diff = abs(E_pol_band_sc-E_pol_band_kpt)
            #print(f"diff = {diff:3.2f} microHa")
            if diff > max_diff_band:
                max_diff_band = diff
print(f"Max diff molecular: {max_diff:+14.10f} Ha")
print(f"Max diff molecular: {max_diff:+3.2e} Ha")
print(f"Max diff bulk: {max_diff_band:+14.10f} Ha")
print(f"Max diff bulk: {max_diff_band:+3.2e} Ha")

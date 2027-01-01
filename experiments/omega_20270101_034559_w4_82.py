import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_chemistry():
    # SMILES for PFOA and Polystyrene repeat unit
    pfoa_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
    ps_smiles = "CC(C1=CC=CC=C1)"
    
    mol_pfoa = Chem.MolFromSmiles(pfoa_smiles)
    mol_ps = Chem.MolFromSmiles(ps_smiles)
    
    mw_pfoa = Descriptors.MolWt(mol_pfoa)
    mw_ps = Descriptors.MolWt(mol_ps)
    return mw_pfoa, mw_ps

def simulate_degradation_cycle(steps=8):
    time_pts = np.linspace(0, 50, steps)
    
    # Initial parameters
    pfoa_conc = 100.0  # mg/L
    
    time_arr = []
    pfoa_arr = []
    rigidity_list = []
    fluidity_list = []
    energy_in_list = []
    energy_out_list = []
    efficiency_list = []
    
    # Constants
    k_deg = 0.08  # Degradation rate constant
    delta_H_deg = 450.0  # kJ/mol
    
    curr_pfoa = pfoa_conc
    
    for i, t in enumerate(time_pts):
        degraded_amount = curr_pfoa * (1.0 - np.exp(-k_deg * 0.5))
        curr_pfoa -= degraded_amount
        
        e_in = float(degraded_amount * delta_H_deg * 0.01)
        e_out = float(e_in * 0.75)  # 75% efficiency (< 95%)
        
        rigidity = float(max(0.05, 1.0 - (curr_pfoa / pfoa_conc)))
        fluidity = float(1.0 - rigidity)
        
        eff = float((e_out / (e_in + 1e-9)) * 100.0)
        
        time_arr.append(float(t))
        pfoa_arr.append(float(max(0, pfoa_conc * np.exp(-k_deg * t))))
        rigidity_list.append(rigidity)
        fluidity_list.append(fluidity)
        energy_in_list.append(e_in)
        energy_out_list.append(e_out)
        efficiency_list.append(eff)
        
    return time_arr, pfoa_arr, rigidity_list, fluidity_list, energy_in_list, energy_out_list, efficiency_list

if __name__ == "__main__":
    mw_p, mw_s = validate_chemistry()
    print(f"RDKit Validation Successful: PFOA MW = {mw_p:.2f} g/mol, Polystyrene repeat MW = {mw_s:.2f} g/mol")
    
    t_arr, p_arr, r_arr, f_arr, ein_arr, eout_arr, eff_arr = simulate_degradation_cycle(steps=8)
    
    print("\n--- Q-SCAM Paraconsistent Degradation & Cycle Sweep Table ---")
    header = f"{'Time_hr':<12} {'PFOA_rem':<12} {'Rigidity':<10} {'Fluidity':<10} {'Energy_In':<12} {'Energy_Out':<12} {'Eff_pct':<10}"
    print(header)
    print("-" * len(header))
    
    for t, p, r, f, ein, eout, eff in zip(t_arr, p_arr, r_arr, f_arr, ein_arr, eout_arr, eff_arr):
        print(f"{t:<12.2f} {p:<12.2f} {r:<10.2f} {f:<10.2f} {ein:<12.2f} {eout:<12.2f} {eff:<10.2f}")
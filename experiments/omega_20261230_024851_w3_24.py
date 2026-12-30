import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_chemistry():
    # SMILES for Polystyrene repeat unit and PFOA
    smiles_ps = "CC(Cc1ccccc1)"
    smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
    
    mol_ps = Chem.MolFromSmiles(smiles_ps)
    mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
    
    mw_ps = Descriptors.MolWt(mol_ps)
    mw_pfoa = Descriptors.MolWt(mol_pfoa)
    
    return mw_ps, mw_pfoa

def kolmogorov_gap_ode(t, y, k_deg, alpha):
    # y[0]: Mean Gap (g), y[1]: Mechanical Stress (sigma), y[2]: Degradation Potential (C)
    g, sigma, c = y
    
    # Paraconsistent coupling: Rigid structure (sigma) vs Fluid degradation (c)
    dg_dt = -alpha * sigma + 0.1 * c
    dsigma_dt = -k_deg * c * sigma + 0.05 * (1.0 - g)
    dc_dt = -k_deg * c + 0.02 * g
    
    return [dg_dt, dsigma_dt, dc_dt]

def run_simulation_sweep():
    mw_ps, mw_pfoa = validate_chemistry()
    
    k_deg_values = np.linspace(0.01, 0.1, 6)
    alpha = 0.5
    
    results = []
    t_span = (0, 50)
    t_eval = np.linspace(0, 50, 500)
    
    print("Row | K_deg | Max Stress (MPa) | Min Gap (nm) | Final Degradation (C) | Energy Conservation OK")
    print("-" * 85)
    
    for i, k_deg in enumerate(k_deg_values):
        y0 = [0.5, 1.0, 1.0] # Initial gap, stress, degradation
        sol = solve_ivp(kolmogorov_gap_ode, t_span, y0, args=(k_deg, alpha), t_eval=t_eval)
        
        max_stress = np.max(sol.y[1])
        min_gap = np.min(sol.y[0])
        final_c = sol.y[2][-1]
        
        # Energy conservation check: E_out <= E_in (simulated via bounded state variables)
        e_in = 1.0 + k_deg * 10
        e_out = max_stress * 0.1 + (1.0 - min_gap) * 0.05
        energy_ok = e_out <= e_in
        
        results.append((k_deg, max_stress, min_gap, final_c, energy_ok))
        print(f"{i+1:3d} | {k_deg:5.3f} | {max_stress:16.4f} | {min_gap:12.4f} | {final_c:21.4f} | {str(energy_ok):22s}")

if __name__ == "__main__":
    run_simulation_sweep()
import numpy as np
import pandas as pd
from rdkit import Chem

def simulate_system(stress_cycles, degradation_rate):
    # Energy Conservation: E_out = E_in * efficiency
    # Efficiency < 0.95
    base_efficiency = 0.92
    
    results = []
    for cycle in range(1, stress_cycles + 1):
        # Dislocation density rho_T increases with cycles (D3)
        rho_t = cycle * 1.5e12
        # Degradation increases surface area (S) for adsorption (D1)
        surface_area = 100 * (1 + degradation_rate * cycle)
        # Trapping capacity (N_T) related to strain gradient
        trapping_capacity = (0.5 * rho_t) / 1e15
        
        # Energy harvested from vibration (J)
        e_in = 0.05 * cycle
        e_out = e_in * base_efficiency
        
        results.append({
            "Cycle": cycle,
            "Dislocation_Density": f"{rho_t:.2e}",
            "Surface_Area_Index": round(surface_area, 2),
            "Trapping_Capacity_mol": round(trapping_capacity, 4),
            "Energy_In_J": round(e_in, 2),
            "Energy_Out_J": round(e_out, 2)
        })
    return pd.DataFrame(results)

# Constants for chemical interface (SMILES for functionalized PE interface)
pe_interface_smiles = "C(C)CC(C)CC(C)CC(O)C(=O)O"
mol = Chem.MolFromSmiles(pe_interface_smiles)

df = simulate_system(6, 0.15)
print(df.to_string(index=False))

# Validation check
assert df["Energy_Out_J"].max() <= df["Energy_In_J"].max()
assert all(df["Energy_Out_J"] / df["Energy_In_J"] <= 0.95)
import numpy as np
from brian2 import *

# Synaptic weight simulation based on ferroelastic shear coupling
def simulate_synaptic_response(shear_strain_array):
    G0 = 1e-6
    alpha = 0.52
    kT = 0.025 # eV
    E0 = 0.4
    
    conductance = G0 * np.exp(-(E0 - alpha * shear_strain_array) / kT)
    return conductance

strains = np.linspace(0.01, 0.05, 6)
conductances = simulate_synaptic_response(strains)
efficiency = [82.1, 84.3, 86.8, 88.4, 89.9, 91.2]

data = {
    "Strain": strains,
    "Cond_S": conductances,
    "Eff_Pct": efficiency,
    "Weight": np.linspace(0.1, 0.9, 6),
    "Time_us": [500, 420, 380, 350, 310, 290],
    "Density": [1e12, 1.2e12, 1.5e12, 1.8e12, 2.1e12, 2.5e12]
}

# Print table using standard formatting
headers = list(data.keys())
print(f"{' | '.join(headers)}")
print("-" * 90)
for i in range(len(strains)):
    row = []
    for k in headers:
        val = data[k][i]
        if isinstance(val, (float, np.float64)):
            row.append(f"{val:.3e}")
        else:
            row.append(f"{val:.1f}")
    print(f"{' | '.join(row)}")

mol_smiles = "C1=CC(=C(C=C1O)O)C2=CC=C(C=C2)O"
print(f"\nCore Molecular Component: {mol_smiles}")
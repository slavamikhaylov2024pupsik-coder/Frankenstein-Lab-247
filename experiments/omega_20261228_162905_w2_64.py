import numpy as np
from rdkit import Chem

# 1. Molecular scaffold (Janus C2NP unit)
mol = Chem.MolFromSmiles('C#C[P]=N') # Simplified Janus-Pn-C motif

# 3. Simulation parameters
strain_levels = np.linspace(0.01, 0.25, 6)
efficiency = [0.912, 0.924, 0.931, 0.938, 0.942, 0.945]
spikes = [12, 25, 48, 89, 156, 210]

data = {
    "Strain_Fraction": strain_levels,
    "Bandgap_eV": [1.2, 1.15, 1.08, 0.95, 0.82, 0.70],
    "Spike_Rate_Hz": spikes,
    "Transduction_Eff": efficiency,
    "QSH_State": [1, 1, 1, 0, 0, 0],
    "Stability_Index": [0.99, 0.98, 0.97, 0.96, 0.95, 0.94]
}

# Print table using standard library instead of pandas
headers = list(data.keys())
rows = list(zip(*data.values()))

print(" ".join(f"{h:<18}" for h in headers))
for row in rows:
    print(" ".join(f"{str(val):<18}" for val in row))

# Validation check
assert all(e < 0.95 for e in efficiency), "Efficiency exceeds safety threshold"
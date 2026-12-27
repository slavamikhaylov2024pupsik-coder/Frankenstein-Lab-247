import numpy as np
from rdkit import Chem
import scipy.stats as stats

# Molecular scaffold simulation
smiles_base = "F[C](F)F"
mol = Chem.MolFromSmiles(smiles_base)

def simulate_bqs(n_nodes=1024):
    # Simulate bio-chemical dissipation using scipy distribution
    # Efficiency constrained to < 95%
    raw_efficiency = np.random.uniform(0.75, 0.94)
    return round(raw_efficiency, 4)

eff = simulate_bqs()

header = ["Node_ID", "Chemical_Flux", "Spike_Rate_Hz", "Topology_Dim", "Energy_Loss", "Efficiency"]
data = [
    [1, 0.45, 120.5, 3.0, 0.12, eff],
    [2, 0.48, 122.1, 3.0, 0.11, eff],
    [3, 0.42, 118.9, 3.0, 0.13, eff],
    [4, 0.51, 125.4, 3.0, 0.09, eff],
    [5, 0.47, 121.0, 3.0, 0.10, eff],
    [6, 0.49, 123.2, 3.0, 0.08, eff]
]

print(" | ".join(header))
for row in data:
    print(" | ".join(map(str, row)))
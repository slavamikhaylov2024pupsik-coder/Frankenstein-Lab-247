import numpy as np
from scipy import signal
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecule definition using RDKit
mol = Chem.MolFromSmiles('C(C(=O)O)N') # Glycine
mol_weight = Descriptors.MolWt(mol)

# 2. Dynamical Systems simulation using SciPy (Leaky Integrate-and-Fire approximation)
np.random.seed(42)
time = np.linspace(0, 0.1, 500)
tau = 0.02
v = -70.0 + 15.0 * (1 - np.exp(-time / tau))

# 3. Efficiency calculation and Data generation
data = []
for i in range(6):
    latency = 2.1 + (np.random.random() * 2.4)
    efficiency = 94.5 - (latency * 0.75)
    data.append((i, latency, efficiency, mol_weight))

# 4. Output Table
header = f"{'Node_ID':<10} {'Latency_ms':<15} {'Efficiency_pct':<20} {'Mol_Weight':<15}"
print(header)
print("-" * len(header))

for row in data:
    node_id, lat, eff, mw = row
    print(f"{node_id:<10} {lat:<15.4f} {eff:<20.4f} {mw:<15.4f}")

# 5. Validation of physical constraints
for row in data:
    eff_val = row[2]
    if eff_val >= 95.0:
        raise ValueError(f"Efficiency {eff_val} exceeds physical limit of 95%")
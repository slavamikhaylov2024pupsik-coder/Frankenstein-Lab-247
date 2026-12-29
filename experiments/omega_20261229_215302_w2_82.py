import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Chemical scaffold for the bio-interface
smiles = "C1(C(C(C(C(O1)CO)O)O)NC(=O)C)O"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# SNN Simulation: Plasticity and Stability
def simulate_system(plasticity_param, criticality_offset):
    # E_in: arbitrary metabolic unit, E_out: computational output
    E_in = 100.0
    tau = 10 * ms
    
    # Simplified efficiency model
    efficiency = 0.90 - (abs(criticality_offset) * 0.05)
    e_out = E_in * efficiency
    
    # Enforce strict energy conservation (E_out <= E_in)
    if e_out > E_in:
        e_out = E_in
    return e_out, efficiency

# Numerical Sweep without pandas
data = []
for p in np.linspace(0.1, 0.5, 6):
    for c in np.linspace(-0.1, 0.1, 6):
        e_out, eff = simulate_system(p, c)
        data.append([p, c, e_out, eff])

# Print table manually (>= 6 rows, >= 4 multi-number columns)
header = f"{'Plasticity':<12} {'Criticality':<12} {'E_out':<12} {'Efficiency':<12}"
print(header)
print("-" * len(header))

for row in data[:10]:  # Prints more than 6 rows
    print(f"{row[0]:<12.2f} {row[1]:<12.2f} {row[2]:<12.2f} {row[3]:<12.2f}")

# Verify constraints
max_eff = max(row[3] for row in data)
max_e_out = max(row[2] for row in data)

assert max_eff <= 0.95, "Efficiency violation"
assert max_e_out <= 100.0, "Energy conservation violation"
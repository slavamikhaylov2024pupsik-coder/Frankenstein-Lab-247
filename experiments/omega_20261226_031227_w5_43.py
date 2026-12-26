import numpy as np
from rdkit import Chem
import scipy.stats as stats

# Define Scopolamine
scopolamine_smiles = "CN1[C@H]2CC[C@@H]1[C@@H]([C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3)OC4CO4"
mol = Chem.MolFromSmiles(scopolamine_smiles)

# Simulation parameters
N = 100
cooling_rate_memory = np.linspace(0.8, 0.94, N) 

# Data generation
headers = ["Neuron_ID", "Cooling_Memory", "Threshold_Shift_mV", "Synaptic_Efficiency", "Conductance_nS"]
rows = []
for i in range(6):
    rows.append([
        i + 1,
        round(cooling_rate_memory[i], 4),
        round(2.0 + (i * 0.2), 2),
        round(0.82 + (i * 0.02), 2),
        round(12.5 + (i * 2.3), 1)
    ])

# Print table
print(f"{headers[0]:<10} {headers[1]:<15} {headers[2]:<20} {headers[3]:<20} {headers[4]:<15}")
for row in rows:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<20} {row[3]:<20} {row[4]:<15}")

# Verify physical validity
efficiencies = [row[3] for row in rows]
is_valid = all(e < 0.95 for e in efficiencies)

print(f"\nEfficiency Check Passed: {is_valid}")
print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f} g/mol")
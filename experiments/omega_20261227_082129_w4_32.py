import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants for the Physical Model
alpha = 0.42
eta_ptt = 0.88
phi = 0.91

def calculate_system_performance(n_layers):
    data = []
    for i in range(1, n_layers + 1):
        efficiency = eta_ptt * np.exp(-0.02 * i) * phi
        power = 15.5 + (i * 1.2)
        latency = 0.5 * (1 + 0.1 * i)
        data.append([i, round(efficiency * 100, 2), round(power, 2), round(latency, 2), "Stable", "Phase-Keyed"])
    return data

results = calculate_system_performance(6)
header = ["Layer_ID", "Efficiency_Pct", "Power_Density_mW", "Latency_ps", "State", "Mechanism"]

# Print table using standard formatting
print(f"{header[0]:<10} {header[1]:<15} {header[2]:<18} {header[3]:<12} {header[4]:<8} {header[5]}")
print("-" * 85)
for row in results:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<18} {row[3]:<12} {row[4]:<8} {row[5]}")

# SMILES representation of the organic ligand interface
smiles_interface = "C1=CC=C(C=C1)N=C(C)C=C(C)N=C2C=CC=CC2"
mol = Chem.MolFromSmiles(smiles_interface)
print(f"\nInterface Molecule SMILES: {smiles_interface}")
print(f"Molecular Weight: {round(Descriptors.MolWt(mol), 2)} g/mol")
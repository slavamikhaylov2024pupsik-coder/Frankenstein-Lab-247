import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# SMILES for Scopolamine
smiles = "CN1[C@H]2CC[C@@H]1[C@H](O2)C(=O)O[C@H]3[C@H]4CC[C@@H]3N4C"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# Simulation parameters
n_neurons = 8
headers = ["Neuron_ID", "Chem_Conc", "Tau_ms", "Syn_Weight", "Eff_Pct", "Status"]
data = []

for i in range(n_neurons):
    chem_val = np.random.uniform(0.1, 0.5) * (mol_weight / 300)
    efficiency = 94.5 - (i * 1.5) - (chem_val * 1.8)
    
    row = [
        i,
        round(chem_val, 4),
        20.0,
        round(0.5 + chem_val, 3),
        round(efficiency, 2),
        "STABLE" if efficiency > 80 else "CRITICAL"
    ]
    data.append(row)

# Print formatted table
print(f"{headers[0]:<10} {headers[1]:<12} {headers[2]:<8} {headers[3]:<12} {headers[4]:<10} {headers[5]:<10}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<10} {row[1]:<12} {row[2]:<8} {row[3]:<12} {row[4]:<10} {row[5]:<10}")
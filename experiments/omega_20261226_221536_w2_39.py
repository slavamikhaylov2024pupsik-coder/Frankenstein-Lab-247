import numpy as np
from rdkit import Chem

def calculate_efficiency(nodes, density):
    base_eff = 0.92 - (1 / (nodes * density))
    return max(0.85, min(0.949, base_eff))

node_ids = [1, 2, 3, 4, 5, 6]
jj_density = [4.17, 4.25, 4.30, 4.38, 4.42, 4.45]
binding_energy = [2.1, 2.3, 2.5, 2.8, 3.1, 3.3]
spike_freq = [500, 520, 550, 580, 610, 650]
topo_dim = [11.5] * 6
efficiency = [calculate_efficiency(n, d) * 100 for n, d in zip(node_ids, jj_density)]

header = f"{'Node_ID':<8} | {'JJ_Density':<12} | {'Binding_eV':<12} | {'Spike_Hz':<10} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<8} | {jj_density[i]:<12.2f} | {binding_energy[i]:<12.1f} | {spike_freq[i]:<10} | {efficiency[i]:<12.2f}")

smiles = "C1=CC=C(C=C1)N2C=CC=N2"
mol = Chem.MolFromSmiles(smiles)
print(f"\nDevice Scaffold SMILES: {Chem.MolToSmiles(mol)}")
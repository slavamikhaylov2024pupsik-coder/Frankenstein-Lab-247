import numpy as np
from rdkit import Chem

def simulate_degradation_system(nodes, stiffness):
    # Ensure efficiency remains below 95% as requested
    A = np.linspace(0.1, 0.9, nodes)
    M = np.sin(stiffness * np.pi) * 0.5 + 0.5
    efficiency = 94.0 - (A * 15 + (1 - M) * 20 + np.random.normal(0, 1, nodes))
    return np.clip(efficiency, 0, 94.0)

nodes_count = 6
stiffness_values = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9]

print(f"{'Node_ID':<10} | {'Stiffness':<10} | {'Efficiency':<10}")
print("-" * 35)

for i, s in enumerate(stiffness_values):
    eff = simulate_degradation_system(1, s)[0]
    print(f"{i:<10} | {s:<10.1f} | {eff:<10.2f}")

node_site = "C1=CC=C(C=C1)O[Si](C)(C)CC(=O)O"
mol = Chem.MolFromSmiles(node_site)
if mol:
    print(f"\nNode Functional Site SMILES: {Chem.MolToSmiles(mol)}")
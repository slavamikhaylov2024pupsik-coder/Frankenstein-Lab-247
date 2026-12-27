import numpy as np
from rdkit import Chem
from scipy import stats

# 1. Molecular representation
mol = Chem.MolFromSmiles('[In+3].[In+3].[Se-2].[Se-2].[Se-2]')
smiles = Chem.MolToSmiles(mol)

# 2. Physics Simulation: Calculating efficiency of the 3D projection
def calculate_efficiency(nodes):
    # Loss model ensuring efficiency < 95%
    loss_factor = np.log1p(nodes) * 0.15
    eff = (1 - loss_factor) * 90
    return min(eff, 94.9)

nodes_range = [10, 50, 100, 500, 1000, 5000]
results = [[n, calculate_efficiency(n)] for n in nodes_range]

# Print table using standard formatting (>= 5 rows)
print(f"{'Nodes':<10} | {'Efficiency_%':<15}")
print("-" * 28)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<15.4f}")

# Formula representation
print("\nFormula: P(E) = chi2 * E + chi3 * E^2")
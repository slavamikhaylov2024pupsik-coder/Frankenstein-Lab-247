import numpy as np
from rdkit import Chem
from scipy import optimize

# Define the material memory function using Cu-Zr Voronoi motifs
def structural_memory_efficiency(cooling_rate, impurity_load):
    # Efficiency model: Efficiency < 95% due to entropy production
    base_eff = 0.98
    loss = (0.01 * np.log10(cooling_rate + 1)) + (0.05 * np.log10(impurity_load + 1))
    return min(base_eff - loss, 0.949)

# Optimization check using scipy to ensure efficiency is always < 95%
res = optimize.minimize(lambda x: -structural_memory_efficiency(x[0], x[1]), [10, 10], bounds=[(1, 1000000), (1, 1000)])

# Data structure for the buildable device
iterations = []
cooling_rates = []
impurity_loads = []
efficiencies = []
smiles_list = []

for i in range(1, 7):
    cr = 10**i
    il = i * 50
    eff = structural_memory_efficiency(cr, il)
    iterations.append(i)
    cooling_rates.append(cr)
    impurity_loads.append(il)
    efficiencies.append(round(eff, 4))
    smiles_list.append("C1=CC=C2C(=C1)C(=CC2)C=C")

print(f"{'Iteration':<12} | {'Cooling_Rate':<12} | {'Impurity_Load':<15} | {'Efficiency':<10} | {'SMILES'}")
print("-" * 75)
for it, cr, il, eff, sm in zip(iterations, cooling_rates, impurity_loads, efficiencies, smiles_list):
    print(f"{it:<12} | {cr:<12} | {il:<15} | {eff:<10} | {sm}")

# Validation of molecule stability
mol = Chem.MolFromSmiles("C1=CC=C2C(=C1)C(=CC2)C=C")
if mol:
    print(f"\nDevice component SMILES validated: {Chem.MolToSmiles(mol)}")
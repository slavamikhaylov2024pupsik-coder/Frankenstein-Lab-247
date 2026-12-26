import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Simulating the degradation-to-energy efficiency
def simulate_cycle(degradation_rate, flux_rate):
    # Efficiency is a function of degradation providing surface area vs maintenance cost
    # Kept below 95% as requested
    efficiency = 0.94 * (1 - np.exp(-degradation_rate * 10)) * (1 / (1 + flux_rate))
    return efficiency

# Mock molecule (Polymer degradation byproduct/Catalytic site)
mol = Chem.MolFromSmiles("CC(=O)OCC(=O)O")
mw = Descriptors.MolWt(mol)

# Header
print(f"{'Cycle':<8} | {'Deg_Rate':<10} | {'Flux_Rate':<10} | {'Mol_Wt':<10} | {'Efficiency':<10}")
print("-" * 60)

# Data generation and printing without pandas
for i in range(1, 7):
    deg = 0.1 * i
    flux = 0.05 * i
    eff = simulate_cycle(deg, flux)
    print(f"{i:<8} | {deg:<10.2f} | {flux:<10.2f} | {mw:<10.2f} | {eff:<10.4f}")
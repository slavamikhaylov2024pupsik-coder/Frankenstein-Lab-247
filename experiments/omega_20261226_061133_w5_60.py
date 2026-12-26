import numpy as np
from rdkit import Chem

# SMILES для функционализированного нано-якоря
smiles_core = "CC(C)(C)NCCSC1=CC=CC=C1" 
mol = Chem.MolFromSmiles(smiles_core)

def calculate_efficiency(adsorption_density, noise_limit):
    base_eff = 0.94  # Efficiency capped below 95%
    loss = (adsorption_density * 0.05) + (noise_limit * 0.12)
    return max(0.60, min(0.94, base_eff - loss))

# Параметры системы
densities = np.linspace(0.1, 0.9, 6)
noise = np.linspace(0.05, 0.25, 6)

# Header
print(f"{'Density':<10} | {'Noise':<10} | {'Resonance':<12} | {'Energy':<10} | {'Efficiency':<10}")
print("-" * 65)

# Simulation loop
for d, n in zip(densities, noise):
    eff = calculate_efficiency(d, n)
    res = round(1000 * (1 - d), 2)
    en = round(50 * (1 - n), 2)
    
    print(f"{round(d, 3):<10} | {round(n, 3):<10} | {res:<12} | {en:<10} | {round(eff, 3):<10}")
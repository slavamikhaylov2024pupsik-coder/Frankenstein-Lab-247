import numpy as np
from rdkit import Chem

# Параметры системы: деградация как источник питания
N_JJ = 363168
decay_rate = 0.042 
efficiency = 0.88  

def simulate_stability(n_steps):
    data = []
    current_flux = 1.0
    for t in range(n_steps):
        rigidity = current_flux * (1 - decay_rate)
        fluidity = decay_rate * 0.95
        output_power = (rigidity + fluidity) * efficiency
        data.append([t, round(rigidity, 4), round(fluidity, 4), round(output_power, 4), round(current_flux, 4), decay_rate])
        current_flux -= (decay_rate * 0.01)
    return data

results = simulate_stability(6)

# Форматированный вывод таблицы без pandas
header = f"{'Step':<6} | {'Rigidity':<10} | {'Fluidity':<10} | {'Power':<10} | {'Flux':<10} | {'Degradation':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10} | {row[5]:<10}")

# SMILES для молекулярного каркаса с использованием RDKit
scaffold = "CN1[C@H]2CC[C@@H]1[C@H]([C@@H](C2)OC(=O)[C@H](CO)C3=CC=CC=C3)O"
mol = Chem.MolFromSmiles(scaffold)
if mol:
    print(f"\nScaffold SMILES: {Chem.MolToSmiles(mol)}")
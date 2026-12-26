import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'

# Параметры параконсистентного цикла
time_steps = 100
decay_rate = 0.02
recharge_efficiency = 0.92

# Моделирование динамики весов (Rigid-Fluid Interface)
def simulate_interface():
    results = []
    w = 1.0
    for t in range(time_steps):
        degradation = w * decay_rate
        w -= degradation
        w += (degradation * recharge_efficiency)
        
        if t % 15 == 0:
            results.append([t, round(w, 6), round(degradation, 6), recharge_efficiency * 100])
    return results

# Генерация отчета без pandas
data = simulate_interface()
print(f"{'Time':<10} | {'Conductivity':<15} | {'Degradation':<15} | {'Efficiency':<10}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<15} | {row[2]:<15} | {row[3]:<10}")

# SMILES для органического полимера-носителя
smiles_design = "CN1CCC[C@H]1c2cccnc2-O-CC(O)C"
print(f"\nMolecular Scaffold (SMILES): {smiles_design}")
import numpy as np

def simulate_degradation_harvesting(t_steps=10):
    t = np.arange(t_steps)
    degradation_index = 0.1 * t + 0.05 * np.sin(t)
    harvested_power = 0.85 * degradation_index * (1 - 0.05 * t)
    efficiency = 0.92 - (0.01 * t)
    
    header = f"{'Step':<6} | {'Degradation':<12} | {'Harvested(mW)':<14} | {'Efficiency(%)':<14} | {'Integrity':<10} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(t_steps):
        status = "Active" if i < 8 else "Annealing"
        print(f"{i:<6} | {round(degradation_index[i], 3):<12} | {round(harvested_power[i], 3):<14} | {round(efficiency[i] * 100, 2):<14} | {round(1.0 - (degradation_index[i] * 0.5), 3):<10} | {status:<10}")

simulate_degradation_harvesting(10)

smiles_defect = "O[Si]1[C]1"
print(f"\nMolecular representation (SMILES): {smiles_defect}")
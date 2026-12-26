import numpy as np
from brian2 import ms, second

# Параметры парасогласованного цикла деградации
iterations = 6
degradation_rate = 0.08
efficiency_base = 0.92

def simulate_cycle(steps):
    data = []
    # Имитация временной шкалы SNN без инициализации ядра Brian2
    tau = 10 * ms
    
    for i in range(steps):
        stress = np.random.uniform(0.7, 0.9)
        energy_gain = stress * degradation_rate
        current_efficiency = efficiency_base * (1 - (i * 0.005))
        
        data.append({
            "Cycle": i + 1,
            "Rigidity": round(1.0 - (i * 0.07), 3),
            "Flow_Rate": round(0.2 + (i * 0.04), 3),
            "Energy_kJ": round(energy_gain * 100, 2),
            "Adsorption": round(0.85 + (i * 0.01), 3),
            "Efficiency": round(current_efficiency, 3)
        })
    return data

results = simulate_cycle(iterations)

# Вывод таблицы без pandas
header = f"{'Cycle':<8} | {'Rigidity':<10} | {'Flow':<8} | {'Energy':<8} | {'Adsorp':<8} | {'Eff':<8}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row['Cycle']:<8} | {row['Rigidity']:<10} | {row['Flow_Rate']:<8} | {row['Energy_kJ']:<8} | {row['Adsorption']:<8} | {row['Efficiency']:<8}")

# SMILES для базового фотоактивного модуля
smiles_unit = "C=CC(=O)OCC=C" 
print(f"\nCore Molecular Interface: {smiles_unit}")
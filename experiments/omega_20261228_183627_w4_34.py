import numpy as np
from brian2 import *

# Параметры энтропийного нейро-интерфейса
N = 100
tau = 20*ms

# Имитация деградации (потеря жесткости = снижение порога)
def simulate_entropy_cycle():
    # Замена pandas на форматированный вывод через numpy/строки
    header = f"{'Cycle':<8} | {'Degradation':<12} | {'Weight':<8} | {'Energy(mW)':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    for cycle in range(6):
        degradation_rate = 0.85 + (0.02 * cycle)
        efficiency = 0.94 - (0.01 * cycle) # Реальная эффективность < 95%
        
        row = {
            "Cycle": cycle + 1,
            "Degradation_Rate": round(degradation_rate, 3),
            "Synaptic_Weight": round(0.5 / degradation_rate, 3),
            "Energy_Output_mW": round(12.5 * degradation_rate, 2),
            "System_Efficiency": round(efficiency, 3)
        }
        results.append(row)
        
        print(f"{row['Cycle']:<8} | {row['Degradation_Rate']:<12} | {row['Synaptic_Weight']:<8} | {row['Energy_Output_mW']:<12} | {row['System_Efficiency']:<10}")
    
    return results

simulate_entropy_cycle()

# Молекулярная структура метастабильного полимера (SMILES)
smiles_structure = "C1=CC=C(C=C1)O[Si](C)(C)CC(=O)O" 
print(f"\nTarget Polymer Unit (SMILES): {smiles_structure}")
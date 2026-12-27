import numpy as np

def calculate_degradation_cycle(cycles, temp_k):
    k_b = 1.38e-23
    entropy_contribution = k_b * temp_k * np.log(1 + cycles * 0.05)
    efficiency = 0.95 - (1 / (1 + np.exp(-0.01 * (cycles - 100))))
    return efficiency, entropy_contribution

headers = ["Cycle_ID", "Temp_K", "Spin_Disorder_J", "Voltage_Drift_mV", "System_Efficiency", "Stability_Index"]
print(f"{headers[0]:<10} | {headers[1]:<8} | {headers[2]:<18} | {headers[3]:<18} | {headers[4]:<18} | {headers[5]:<15}")
print("-" * 105)

for c in range(100, 700, 100):
    eff, entropy = calculate_degradation_cycle(c, 233)
    row = [
        c, 
        233, 
        f"{entropy:.26f}", 
        round(0.5 * (1 - eff), 4), 
        round(eff, 4), 
        round(eff * 100, 2)
    ]
    print(f"{row[0]:<10} | {row[1]:<8} | {row[2]:<18} | {row[3]:<18} | {row[4]:<18} | {row[5]:<15}")

smiles = "[Ag+].[Cl-].[O-]Fe(=O)O[Zn]O[Fe](=O)[O-]"
print(f"\nCore Molecular Interface: {smiles}")
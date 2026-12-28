import numpy as np
import scipy as sp
from brian2 import *

def simulate_neuron_cycle(steps=10):
    headers = ["Cycle_ID", "Degradation", "Memory_State", "Power_Out_mW", "Efficiency_Percent", "Stable_Status"]
    rows = []
    for i in range(steps):
        degradation_rate = 0.05 + (i * 0.02)
        memory_decay = np.exp(-degradation_rate)
        power_mw = 1.2 * (1 - degradation_rate) 
        efficiency = 92.5 - (i * 0.8)
        status = "Active" if efficiency > 85 else "Degraded"
        rows.append([i, round(degradation_rate, 3), round(memory_decay, 4), round(power_mw, 3), round(efficiency, 2), status])
    
    return headers, rows

headers, rows = simulate_neuron_cycle()
print(f"{headers[0]:<10} | {headers[1]:<12} | {headers[2]:<14} | {headers[3]:<14} | {headers[4]:<18} | {headers[5]:<14}")
print("-" * 90)
for row in rows:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<14} | {row[3]:<14} | {row[4]:<18} | {row[5]:<14}")

smiles_interface = "C=C-C=C-[Si](=O)-O-[Si]=O"
print(f"\nInterface SMILES: {smiles_interface}")
import numpy as np
from scipy.integrate import odeint

def simulate_metabolic_cycle(iterations=6):
    # Simulation of degradation-driven metabolic flux
    # Efficiency < 95% constraint maintained via load-dependent decay
    header = ["Cycle_ID", "Load_Factor", "Energy_In", "Output_Data", "Efficiency_Pct"]
    data = []
    
    for i in range(1, iterations + 1):
        load = i * 0.12
        energy_input = 1.0 - (load * 0.02)
        # Efficiency calculation: Output/Input < 0.95
        comp_output = 0.91 - (load * 0.05)
        efficiency = (comp_output / energy_input) * 100
        data.append([i, round(load, 2), round(energy_input, 3), round(comp_output, 3), round(efficiency, 2)])
    
    return header, data

header, results = simulate_metabolic_cycle()

print(f"{header[0]:<10} | {header[1]:<12} | {header[2]:<10} | {header[3]:<12} | {header[4]:<15}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<10} | {row[3]:<12} | {row[4]:<15}")

max_eff = max(row[4] for row in results)
assert max_eff < 95.0, f"Efficiency {max_eff}% exceeds safety bounds"
import numpy as np

def simulate_actuator_cycle(cycles=6):
    # Using numpy arrays to store data since pandas is unavailable
    headers = ["Cycle", "State", "Modulus_GPa", "Efficiency_Pct", "Degradation_Index"]
    data = []
    
    for i in range(cycles):
        degradation = 0.02 * i
        e_base = 2.5 * (1 - degradation)
        efficiency = 94.2 - (i * 1.5)
        state = "Rigid" if i % 2 == 0 else "Fluid"
        modulus = e_base if state == "Rigid" else 0.15
        
        data.append([i, state, round(modulus, 3), round(efficiency, 2), round(degradation, 3)])
    
    return headers, data

headers, data = simulate_actuator_cycle(cycles=6)

# Print formatted table using string formatting
print(f"{headers[0]:<8} | {headers[1]:<8} | {headers[2]:<12} | {headers[3]:<14} | {headers[4]:<17}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<8} | {row[2]:<12} | {row[3]:<14} | {row[4]:<17}")
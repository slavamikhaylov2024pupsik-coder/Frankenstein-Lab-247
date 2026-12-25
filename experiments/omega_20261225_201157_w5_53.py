import numpy as np

def simulate_concrete_healing(initial_crack_volume, cycles):
    # efficiency < 95% based on metabolic limits of bacteria
    efficiency = 0.92
    h2o2_concentration = 0.03
    healing_constant = 0.15
    
    current_crack = initial_crack_volume
    results = []
    
    for i in range(cycles):
        # Chemistry: H2O2 breakdown triggers precipitation
        precipitation = (current_crack * healing_constant * efficiency) * (1 + h2o2_concentration)
        current_crack -= precipitation
        results.append(max(0, current_crack))
        
    return results

initial_vol = 100.0
cycles = 10
data = simulate_concrete_healing(initial_vol, cycles)

print("Simulation of crack volume over time (mm^3):")
for i, val in enumerate(data):
    print(f"Cycle {i+1}: {val:.4f}")
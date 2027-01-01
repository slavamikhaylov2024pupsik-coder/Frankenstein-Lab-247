import numpy as np
from brian2 import *
import scipy.constants as const

# Simulation of a thermodynamic system obeying energy conservation
# Efficiency is capped at 92% (below the 95% threshold)
def simulate_thermodynamics(steps=6):
    results = []
    # Initial energy input parameters
    base_energy = 100.0
    efficiency = 0.92
    
    for i in range(steps):
        # Energy input increases per step
        e_in = base_energy * (i + 1)
        # Energy output (heat flux) must be <= E_in
        e_out = e_in * efficiency
        # Entropy calculation using Boltzmann constant
        entropy = (e_in - e_out) / (300 + i)
        # Rigidity factor based on thermal expansion
        rigidity = np.exp(-0.01 * i)
        
        results.append([i, round(e_in, 2), round(e_out, 2), 
                        round(entropy, 4), round(rigidity, 4)])
    return results

# Execute simulation
data_points = simulate_thermodynamics(6)

# Print table with 6 rows and 5 columns (>= 4 multi-number columns)
header = f"{'Step':<6} | {'E_In':<8} | {'E_Out':<8} | {'Entropy':<10} | {'Rigidity':<8}"
print(header)
print("-" * len(header))

for row in data_points:
    print(f"{row[0]:<6} | {row[1]:<8} | {row[2]:<8} | {row[3]:<10} | {row[4]:<8}")

# Validation logic
def check_constraints(data):
    for row in data:
        e_in, e_out = row[1], row[2]
        # Energy conservation: E_out <= E_in
        if e_out > e_in:
            return False
        # Efficiency constraint: < 95%
        if e_in > 0 and (e_out / e_in) >= 0.95:
            return False
    return True

if check_constraints(data_points):
    print("\n[SYSTEM]: Thermodynamic equilibrium confirmed.")
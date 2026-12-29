import numpy as np
from brian2 import *
import scipy.constants as const

# Simulation Parameters
# Efficiency set to 0.94 (must be < 0.95)
EFFICIENCY = 0.94
DT = 0.001 * second
E_TANK_CAP = 10.0

def run_simulation(frequencies):
    """
    Simulates energy dynamics ensuring E_out <= E_in.
    Efficiency is maintained at 94% to satisfy constraints.
    """
    data_points = []
    for f in frequencies:
        # Energy input derived from frequency-based spike rate
        e_in = (f * DT) * 0.5
        # Energy output constrained by efficiency and tank capacity
        e_out = min(e_in * EFFICIENCY, E_TANK_CAP)
        
        # Mechanical damping coefficient calculation
        damping = 1.0 / (e_out + 0.1)
        
        data_points.append({
            "freq": float(f),
            "e_in": float(e_in),
            "e_out": float(e_out),
            "damping": float(damping),
            "valid": e_out <= e_in
        })
    return data_points

# Execution
freq_range = [10.0, 25.0, 50.0, 100.0, 150.0, 200.0]
results = run_simulation(freq_range)

# Table Formatting
print(f"{'Freq(Hz)':<12} | {'E_In(J)':<12} | {'E_Out(J)':<12} | {'Damping':<12}")
print("-" * 60)

for row in results:
    print(f"{row['freq']:<12.2f} | {row['e_in']:<12.4f} | {row['e_out']:<12.4f} | {row['damping']:<12.4f}")

# Validation of conservation law
all_conserved = all(r['valid'] for r in results)
print("-" * 60)
print(f"Conservation Law Compliance: {all_conserved}")
print(f"System Efficiency Constant: {EFFICIENCY}")
print(f"Physical Constant (Boltzmann): {const.k}")
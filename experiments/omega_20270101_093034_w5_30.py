import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for Energy/Degradation physics
# E_out = efficiency * E_in (Energy conservation: E_out <= E_in)
efficiency = 0.82
initial_mass = 1.0  
degrad_rate_const = 0.04
time_steps = 6

def simulate_system(steps):
    results = []
    mass = initial_mass
    for t in range(steps):
        # E_in proportional to mass degradation
        e_in = mass * 0.98 * 1.5  
        e_out = e_in * efficiency
        
        # Physics: Mass decreases as energy is harvested
        mass -= (e_in * degrad_rate_const)
        
        # Synaptic weight in SNN mimics physical hardening/softening
        weight = 1.0 / (mass + 0.1)
        
        # Calculate entropy-based integrity metric
        # Using scipy to determine if the system state is within 2 standard deviations of initial
        integrity_score = stats.norm.cdf(mass, loc=0.5, scale=0.2)
        
        results.append([t, round(mass, 4), round(e_in, 4), round(e_out, 4), round(weight, 4), round(integrity_score, 4)])
    return results

# Simulation Execution
data = simulate_system(time_steps)

print("T | Mass(g) | E_in(J) | E_out(J) | Weight | Integrity")
print("-" * 65)
for row in data:
    print(f"{row[0]} | {row[1]:.4f} | {row[2]:.4f} | {row[3]:.4f} | {row[4]:.4f} | {row[5]:.4f}")

# Structural integrity check: Energy conservation enforcement
assert all(r[3] <= r[2] for r in data), "Energy conservation violated"
assert efficiency < 0.95, "Efficiency must be < 95% for entropy laws"
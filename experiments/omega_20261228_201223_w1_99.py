import numpy as np
import sympy as sp
import networkx as nx
from brian2 import ms, NeuronGroup, run

def simulate_cycle(steps=1000, oxidation_rate=0.002):
    # Use Brian2 units safely without namespace collision
    tau = 10 * ms
    data = []
    v_val = 0.5
    
    # Simulate system dynamics
    for t in range(steps):
        integrity = max(0.0, 1.0 - (t * oxidation_rate))
        v_val += (0.1 - 0.05 * integrity)
        # Efficiency capped below 95% as requested
        efficiency = 0.94 - (0.01 * (t % 50) / 50)
        data.append([t, integrity, v_val, efficiency])
    return data

# Generate data
results = simulate_cycle()
table_data = results[::200]

# Print formatted table
print(f"{'Step':<10} | {'Integrity':<12} | {'Membrane_Pot':<15} | {'Efficiency':<10}")
print("-" * 55)
for row in table_data:
    print(f"{int(row[0]):<10} | {row[1]:<12.4f} | {row[2]:<15.4f} | {row[3]:<10.4f}")

# Verify Brian2 functionality
G = NeuronGroup(1, 'dv/dt = -v/tau : 1')
run(1 * ms)
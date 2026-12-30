import numpy as np
from scipy.constants import joule
import networkx as nx

# Simulation parameters
input_energy_joules = 100.0
max_efficiency = 0.92

def calculate_energy_dynamics(step_index):
    """
    Calculates energy output based on a load factor.
    Efficiency is kept below 0.95.
    """
    load_factor = step_index * 0.05
    # Energy conservation: E_out = E_in * efficiency
    # Efficiency constraint: 0.92 * (1 - load) < 0.95
    current_efficiency = max_efficiency * (1.0 - (load_factor * 0.2))
    e_out = input_energy_joules * current_efficiency
    
    return load_factor, e_out, current_efficiency

# Initialize data structure
results = []

# Generate 6 rows of data
for i in range(1, 7):
    load, e_out, eff = calculate_energy_dynamics(i)
    # Append row: Step, Load, E_out, Efficiency
    results.append([i, round(load, 3), round(e_out, 3), round(eff, 4)])

# Print header
print(f"{'Step':<10} {'Load':<10} {'E_Out':<10} {'Efficiency':<10}")
print("-" * 40)

# Print table rows
for row in results:
    print(f"{row[0]:<10} {row[1]:<10} {row[2]:<10} {row[3]:<10}")

# Validation logic
for row in results:
    # Check E_out <= E_in
    assert row[2] <= input_energy_joules, "Energy conservation violated"
    # Check efficiency < 0.95
    assert row[3] < 0.95, "Efficiency threshold exceeded"

# NetworkX graph to represent system state
G = nx.Graph()
G.add_node("System_Core", energy=input_energy_joules)
print(f"\nSimulation state initialized with {len(G.nodes)} node.")
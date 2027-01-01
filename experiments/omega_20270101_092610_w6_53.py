import numpy as np
import scipy.constants as const
import networkx as nx

def simulate_metamaterial_cycle(light_intensity, degradation_rate):
    """
    Simulates energy transformation in a metamaterial cycle.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    # Magnetization (M) is a fraction of input light
    M = light_intensity * 0.85
    # Chemical Flux (C) depends on degradation
    C = M * degradation_rate * 0.92
    # Structural Stiffness (S) is the output energy
    # Total output (S) must be less than input (light_intensity)
    S = (M + C) * 0.45 
    
    return [light_intensity, M, C, S]

# Initialize simulation parameters
results = []
for i in range(1, 7):
    intensity = float(i * 10.0)
    degradation = 0.5 + (i * 0.05)
    results.append(simulate_metamaterial_cycle(intensity, degradation))

# Print header
print(f"{'Light':<10} | {'Magnet':<10} | {'ChemFlux':<10} | {'Stiffness':<10}")
print("-" * 45)

# Print table rows
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f}")

# Energy conservation validation using numpy
data_array = np.array(results)
light_in = data_array[:, 0]
stiffness_out = data_array[:, 3]
efficiency = stiffness_out / light_in

# Verify constraints
assert np.all(efficiency < 0.95), "Efficiency constraint violated"
assert np.all(stiffness_out <= light_in), "Energy conservation violated"

# Network representation of the molecular core
G = nx.Graph()
G.add_edge("Fe", "O")
G.add_edge("O", "C")
G.add_edge("C", "C")
G.add_edge("C", "Fe")

print(f"\nSimulation complete. Max Efficiency: {np.max(efficiency):.2f}")
print(f"Molecular Core Nodes: {list(G.nodes())}")
print(f"System Entropy Constant: {const.k:.2e} J/K")
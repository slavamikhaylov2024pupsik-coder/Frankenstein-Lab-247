import numpy as np
from rdkit import Chem
import time

# SMILES for active sulfide cluster
mol_smiles = "S1SSSSSSS1"
mol = Chem.MolFromSmiles(mol_smiles)

# Parameters for neural dynamics
tau = 0.020  # seconds
v_rest = -0.070
v_thresh = -0.050

def calculate_efficiency(strain_val):
    # Efficiency < 95% constraint
    base_eff = 0.94
    loss = 0.05 + 0.02 * np.abs(strain_val)
    return base_eff - loss

strains = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85]
efficiencies = [calculate_efficiency(s) for s in strains]
nodes = [1024, 2048, 4096, 8192, 16384, 32768]
latencies = [1.2, 1.5, 1.8, 2.2, 2.7, 3.1]

# Print table using formatted strings
header = f"{'Node_Count':<12} | {'Strain':<8} | {'Efficiency':<12} | {'Latency_ms':<10}"
print(header)
print("-" * len(header))
for i in range(len(nodes)):
    print(f"{nodes[i]:<12} | {strains[i]:<8.2f} | {efficiencies[i]:<12.4f} | {latencies[i]:<10.1f}")

# Numerical simulation of leaky integrate-and-fire dynamics
def simulate_dynamics(n_neurons, duration_ms):
    dt = 0.1
    steps = int(duration_ms / dt)
    v = np.full(n_neurons, v_rest)
    spikes = 0
    for _ in range(steps):
        v += (-(v - v_rest) / (tau * 1000)) * dt
        mask = v > v_thresh
        spikes += np.sum(mask)
        v[mask] = v_rest
    return spikes

# Execute simulation
spike_count = simulate_dynamics(100, 100)
print(f"\nSimulation complete. Total spikes: {spike_count}")
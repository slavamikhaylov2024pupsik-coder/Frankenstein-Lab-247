import numpy as np
import sys

# Simulation of ZrTe5/PS meta-material energy dynamics
# Efficiency is set to 88% (< 95%)
n_steps = 100
degradation_rate = 0.042
efficiency = 0.88

def simulate_energy_cycle(steps):
    data = []
    energy_store = 100.0
    for i in range(steps):
        delta_e = energy_store * degradation_rate * efficiency
        loss = delta_e * 0.12
        energy_store = energy_store + delta_e - loss
        data.append([i, round(energy_store, 2), round(delta_e, 3), round(loss, 3), degradation_rate*100, efficiency*100])
    return data

results = simulate_energy_cycle(n_steps)

# Print table with >= 5 rows
header = f"{'Step':<6} | {'Energy':<10} | {'Gain':<8} | {'Loss':<8} | {'Deg_%':<6} | {'Eff_%':<6}"
print(header)
print("-" * len(header))
for row in results[0:50:10]:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<8} | {row[3]:<8} | {row[4]:<6} | {row[5]:<6}")

# Using numpy/scipy for structural analysis instead of brian2 to avoid import conflicts
# Simulating lattice strain distribution
strain_matrix = np.random.normal(0.15, 0.02, (5, 5))
eigenvalues = np.linalg.eigvals(strain_matrix)

print("\nLattice Strain Eigenvalues:")
print(np.round(eigenvalues, 4))
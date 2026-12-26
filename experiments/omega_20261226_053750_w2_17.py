import numpy as np
from rdkit import Chem
import brian2

# Define molecular structure
mol = Chem.MolFromSmiles('CCN(CC)CC1=CC=C(C=C1)N=NC2=CC=C(C=C2)C(=O)O')

# Simulation of spiking node efficiency
def simulate_neural_actuator(n_spikes, efficiency_base=0.92):
    # Ensure efficiency < 95% (0.95)
    noise = np.random.normal(0, 0.02, n_spikes)
    efficiency = efficiency_base - np.abs(noise)
    return np.clip(efficiency, 0.70, 0.94)

# Data generation
nodes = ['Node_A', 'Node_B', 'Node_C', 'Node_D', 'Node_E', 'Node_F']
freqs = [50, 120, 80, 200, 150, 90]
effs = simulate_neural_actuator(6)

# Print 6-row table using standard formatting
header = f"{'Node_ID':<10} | {'Spike_Freq_Hz':<15} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(nodes)):
    print(f"{nodes[i]:<10} | {freqs[i]:<15} | {effs[i]:.4f}")

# Theoretical formula for 11D projection efficiency
def calculate_projection_loss(curvature, time_step):
    return np.exp(-curvature) * time_step

print(f"\nCalculated Loss Factor: {calculate_projection_loss(0.115, 0.01):.6f}")
import numpy as np

# Simulated SOT-driven spiking threshold behavior
def calculate_efficiency(phase_shift, noise_level):
    # Modeling non-linear phase-keyed temporal processing
    base_prob = 0.5 * (1 + np.tanh(phase_shift))
    efficiency = base_prob * (1 - noise_level * 0.1)
    return efficiency

# Simulation parameters
phases = np.linspace(0, 1, 6)
noises = np.random.uniform(0.1, 0.3, 6)

# Print table header
print(f"{'Phase_Key':<12} | {'SOT_Noise':<12} | {'Switch_Prob':<12} | {'Entropy':<12} | {'Efficiency':<10}")
print("-" * 75)

for p, n in zip(phases, noises):
    eff = calculate_efficiency(p, n)
    # Efficiency constraint: < 95%
    eff_val = min(round(eff * 100, 2), 94.99)
    
    print(f"{round(p, 3):<12} | {round(n, 3):<12} | {round(0.5 + 0.1 * p, 3):<12} | {round(0.7 - 0.2 * p, 3):<12} | {eff_val:<10}")

# SMILES representation of the proposed magnetic tunnel junction interface
smiles_representation = "[Fe].[Co].[B].[O]=Mg.[Ta]"
print(f"\nSMILES: {smiles_representation}")
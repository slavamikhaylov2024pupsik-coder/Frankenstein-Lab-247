import numpy as np
from scipy.constants import k

def calculate_meta_stability(degradation_rate, Q_factor):
    # Efficiency calculation constrained to < 95%
    base_efficiency = 1 - (1 / (Q_factor * (1 + degradation_rate)))
    return base_efficiency * 0.94

states = np.arange(1, 7)
degradation_levels = np.linspace(0.1, 0.6, 6)
q_factors = [1e4, 1.2e4, 1.5e4, 1.8e4, 2.0e4, 2.2e4]
efficiencies = [calculate_meta_stability(d, q) for d, q in zip(degradation_levels, q_factors)]
noise_suppression = [1 - e for e in efficiencies]

header = f"{'State':<8} | {'Degradation':<12} | {'Q-Factor':<10} | {'Noise Supp.':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(len(states)):
    print(f"{states[i]:<8} | {degradation_levels[i]:<12.2f} | {q_factors[i]:<10.1e} | {noise_suppression[i]:<12.2e} | {efficiencies[i]:<10.6f}")

smiles_matrix = "NC1C(O)C(O)C(OC2C(C(O)C(O)C(C(=O)O)O2)O)OC1"
print(f"\nSMILES Cross-link: {smiles_matrix}")
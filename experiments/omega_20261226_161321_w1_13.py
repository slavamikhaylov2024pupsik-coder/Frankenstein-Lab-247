import numpy as np
from scipy.integrate import odeint

def calculate_dnma_performance(degradation_rate, adaptation_cycles):
    # Model: Efficiency = (Energy_Output / Energy_Input) * (1 - Entropy_Loss)
    # Entropy_Loss scales with degradation_rate but is mitigated by adaptation
    efficiency = 0.98 * np.exp(-degradation_rate * 0.1) * (1 - 0.05 / np.sqrt(adaptation_cycles + 1))
    return efficiency

cycles = np.arange(1, 7)
header = f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Efficiency':<12} | {'SNR_dB':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))

for c in cycles:
    deg = 0.02 * c
    eff = calculate_dnma_performance(deg, c)
    snr = round(25 - (deg * 10), 2)
    stab = round(0.95 - (deg * 0.2), 3)
    
    print(f"{c:<10} | {round(deg, 3):<12} | {round(eff, 4):<12} | {snr:<10} | {stab:<10}")

# Formula for the chemical stability of the polymer matrix
# SMILES: C1=CC=C(C=C1)C(=O)C2=CC=CC=C2 (Benzophenone derivative for UV-crosslinking/reset)
smiles_key = "C1=CC=C(C=C1)C(=O)C2=CC=CC=C2"
print(f"\nCore Polymer Crosslinker SMILES: {smiles_key}")
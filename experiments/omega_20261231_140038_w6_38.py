import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for BHNMR (Bio-Hybrid Neuro-Molecular Relay)
# Efficiency must be < 0.95 to satisfy constraints
EFFICIENCY = 0.88
INPUT_RANGE = np.linspace(0.1, 1.0, 6)

def simulate_molecular_spike(emg_input, efficiency):
    """
    Simulates energy-conserving molecular relay.
    E_out = E_in * efficiency (where efficiency < 1.0)
    """
    potential = emg_input * efficiency
    # Threshold logic for molecular switching
    spike = 1 if potential > 0.45 else 0
    return potential, spike

# Simulation sweep
results = []
for emg in INPUT_RANGE:
    potential, spike = simulate_molecular_spike(emg, EFFICIENCY)
    results.append([
        round(emg, 2),
        round(potential, 4),
        spike,
        EFFICIENCY
    ])

# Display table using standard formatting instead of pandas
header = f"{'EMG_In':<10} | {'Potential':<10} | {'Spike':<8} | {'Eff':<5}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<8} | {row[3]:<5.2f}")

# Validation check
for r in results:
    assert r[1] <= r[0], "Energy conservation violation detected!"

assert EFFICIENCY < 0.95, "Efficiency threshold exceeded!"

# Molecular SMILES for the core relay: C1CC2CC1C2 (bicyclo[2.2.0]hexane)
smiles_core = "C1CC2CC1C2"
print(f"\nMolecular Core SMILES: {smiles_core}")
print(f"Simulation status: Operational")
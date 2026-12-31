import numpy as np
import pandas as pd
from brian2 import *

# Constants for BHNMR (Bio-Hybrid Neuro-Molecular Relay)
EFFICIENCY = 0.88
INPUT_RANGE = np.linspace(0.1, 1.0, 6) # mV EMG signal

def simulate_molecular_spike(emg_input, efficiency):
    # E_out = E_in * efficiency
    # Molecular switching threshold is set to 0.45
    potential = emg_input * efficiency
    spike = 1 if potential > 0.45 else 0
    return potential, spike

# Simulation sweep
results = []
for emg in INPUT_RANGE:
    potential, spike = simulate_molecular_spike(emg, EFFICIENCY)
    results.append({
        "EMG_Input_mV": round(emg, 2),
        "Trans_Potential": round(potential, 4),
        "Spike_Output": spike,
        "Energy_Efficiency": EFFICIENCY
    })

# Display table
df = pd.DataFrame(results)
print(df.to_string(index=False))

# Validation check
assert all(r['Trans_Potential'] <= r['EMG_Input_mV'] for r in results), "Energy violation!"
assert EFFICIENCY < 0.95, "Efficiency threshold exceeded!"

# Molecular SMILES for the core relay: C1CC2CC1C2 (bicyclo[2.2.0]hexane)
smiles_core = "C1CC2CC1C2"
print(f"\nMolecular Core SMILES: {smiles_core}")
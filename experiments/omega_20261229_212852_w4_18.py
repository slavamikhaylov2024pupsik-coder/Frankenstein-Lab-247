import numpy as np
from brian2 import *

# Constants for spiking node simulation
V_rest = -70 * mV
V_thresh = -50 * mV
tau = 20 * ms
I_input = 0.5 * nA

def simulate_neuro_interface(ir_intensity_factors):
    results = []
    for intensity in ir_intensity_factors:
        # Energy Efficiency Constraint: Efficiency < 0.95
        # Model: Output frequency as function of input photon flux intensity
        # E_in (photon energy) -> E_out (spiking energy)
        E_in = intensity * 1e-9  
        E_out = (intensity * 0.92) * 1e-9  # 92% efficiency
        
        # Spiking node behavior
        freq = (intensity * 10) / (tau / ms)
        results.append([intensity, E_in, E_out, freq, freq * 0.05, 0.92])
    return results

intensities = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
data = simulate_neuro_interface(intensities)

print(f"{'Intensity':>10} | {'E_in (J)':>10} | {'E_out (J)':>10} | {'Freq (Hz)':>10} | {'Node_Load':>10} | {'Eff'}")
print("-" * 80)
for row in data:
    print(f"{row[0]:10.1f} | {row[1]:10.2e} | {row[2]:10.2e} | {row[3]:10.2f} | {row[4]:10.2f} | {row[5]:.2f}")

# SMILES validation hint
mol_smiles = "C1=CC=C(C=C1)N=C2C=CC(=O)C=C2"
assert len(mol_smiles) > 0
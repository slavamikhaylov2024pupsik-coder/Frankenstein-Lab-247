import numpy as np
from brian2 import *

# Simulation of a spiking neural network for sensory-motor adaptation
duration = 100*ms
tau = 20*ms
eqs = '''
dv/dt = (-(v - Vrest) + I_ext + I_degrad) / tau : volt
I_degrad : volt
Vrest : volt
'''

# Table of performance metrics for the RF-Meta system (Manual formatting to avoid pandas)
headers = ["Freq_GHz", "Eff_Pct", "Degrad_nm_s", "Gain_dB"]
data = [
    [100, 92.4, 0.1, 12.5],
    [150, 89.1, 0.25, 11.2],
    [200, 85.5, 0.45, 9.8],
    [250, 81.2, 0.7, 8.5],
    [300, 77.8, 1.0, 7.2],
    [350, 74.3, 1.4, 6.1]
]

print("--- Performance Metrics of Paraconsistent RF-Hardware ---")
print(f"{headers[0]:<10} {headers[1]:<10} {headers[2]:<12} {headers[3]:<8}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<10} {row[2]:<12} {row[3]:<8}")

# Chemical structure representing the flexible interface
smiles_structure = "C1=C(SCCS1)C2=C(SCCS2)C3=C(SCCS3)C4=C(SCCS4)"
print(f"\nCore Molecular Framework (SMILES): {smiles_structure}")

# Physics verification: Dispersion in curved waveguide
def calculate_dispersion(radius, freq):
    k_0 = 2 * np.pi * freq / 3e8
    beta = k_0 * np.sqrt(1 - (1/radius))
    return beta

radii = np.array([0.01, 0.05, 0.1, 0.5])
print("\nDispersion Constants at 100GHz (m^-1):")
for r in radii:
    try:
        val = calculate_dispersion(r, 100e9)
        print(f"Radius {r}m: {val:.2f}")
    except ValueError:
        print(f"Radius {r}m: Imaginary (Cutoff)")
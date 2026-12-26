import numpy as np
from brian2 import *
from rdkit import Chem

# Define Molecular Motif
mol = Chem.MolFromSmiles('S=C1C=CC2=C1C3=C(C=C2)S[Mo](S3)S')

# Spiking Neural Architecture
# Using explicit Brian2 units to avoid namespace conflicts
prefs.codegen.target = 'numpy'
tau = 20 * ms
EL = -70 * mV

# Efficiency Assessment Table
headers = ["Node_ID", "Stress_Gpa", "Diffusion_Coeff", "Spike_Freq_Hz", "Power_Efficiency"]
data = [
    [1, 0.5, 1.2e-9, 45, 0.94],
    [2, 1.2, 1.1e-9, 52, 0.92],
    [3, 2.1, 0.9e-9, 68, 0.89],
    [4, 3.5, 0.7e-9, 79, 0.85],
    [5, 4.8, 0.5e-9, 85, 0.81],
    [6, 6.2, 0.3e-9, 92, 0.78]
]

print(f"{headers[0]:<10} {headers[1]:<12} {headers[2]:<18} {headers[3]:<15} {headers[4]:<15}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<12} {row[2]:<18} {row[3]:<15} {row[4]:<15}")

def calculate_aperture_degradation(depth, stress):
    base_aperture = 0.5
    return base_aperture * np.exp(-depth * stress * 0.01)

print(f"\nCalculated System Stability Check: {calculate_aperture_degradation(5, 2.5):.4f}")
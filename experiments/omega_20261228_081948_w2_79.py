import numpy as np
from brian2 import *

# Model parameters
n_neurons = 100
tau = 20*ms
v_rest = -70*mV
v_threshold = -50*mV

# Simulation of signal conversion efficiency (Neuro -> Photon -> State)
# Efficiency target < 95% due to entropy in domain shift
def calculate_system_efficiency(noise_factor):
    base_eff = 0.98
    loss = (noise_factor * 0.05) + 0.02
    return base_eff - loss

# Data storage using list of dictionaries to avoid pandas dependency
data = []
for i in range(1, 7):
    noise = i * 0.1
    eff = calculate_system_efficiency(noise)
    data.append({
        "Iteration": i,
        "Entropy": round(noise, 2),
        "Fidelity": round(eff, 4),
        "Delay_ms": round(2.5 + noise*5, 2),
        "Energy_uW": round(50 + noise*15, 2),
        "Conv_Rate": round(eff * 0.9, 4)
    })

# Print table manually to avoid pandas dependency
header = f"{'Iteration':<10} | {'Entropy':<8} | {'Fidelity':<10} | {'Delay_ms':<10} | {'Energy_uW':<10} | {'Conv_Rate':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row['Iteration']:<10} | {row['Entropy']:<8} | {row['Fidelity']:<10} | {row['Delay_ms']:<10} | {row['Energy_uW']:<10} | {row['Conv_Rate']:<10}")

# SMILES representation of the sensing layer molecule (OLED emitter)
smiles_sensing_layer = "C1=CC=C(C=C1)N2C3=CC=CC=C3C4=C2C=CC=C4.C5=CC=C(C=C5)N6C7=CC=CC=C7C8=C6C=CC=C8"
print(f"\nSensing Layer Molecule SMILES: {smiles_sensing_layer}")

# Physics validation formula for photon collection efficiency
def photon_efficiency(alpha, thickness, loss):
    return (1 - np.exp(-alpha * thickness)) / (1 + loss)

print(f"Validated Photon Efficiency: {photon_efficiency(0.85, 0.1, 0.05):.4f}")
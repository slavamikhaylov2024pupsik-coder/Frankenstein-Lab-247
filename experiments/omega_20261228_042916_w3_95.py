import numpy as np
from scipy.integrate import odeint

# DNST Physical Parameters
duration = 100 
tau = 10.0

def model(v, t, I):
    dvdt = (I - v) / tau
    return dvdt

t = np.linspace(0, duration, 100)
currents = [0.5, 0.6, 0.7, 0.8, 0.9]

def calculate_system_efficiency(degradation_rate):
    base_eff = 0.94 - (degradation_rate * 0.1)
    return max(0.65, base_eff)

# Header
print(f"{'Cycle_ID':<10} | {'Deg_Rate':<10} | {'Entropy':<10} | {'Efficiency':<12} | {'Stability'}")
print("-" * 65)

for i in range(6):
    deg = 0.05 + (i * 0.04)
    eff = calculate_system_efficiency(deg)
    stability = "Stable" if eff > 0.7 else "Degrading"
    print(f"{i:<10} | {round(deg, 3):<10} | {round(deg * 100, 2):<10} | {round(eff, 3):<12} | {stability}")

smiles = "CC(c1ccc(cc1)C)C"
print(f"\nTarget Molecule SMILES: {smiles}")
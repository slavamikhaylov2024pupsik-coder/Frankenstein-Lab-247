import numpy as np
from scipy.integrate import odeint

# Constants for the Entropic Engine (Degradation-Driven Phase Shifter)
def system_dynamics(y, t, k, eff):
    toxin, phase = y
    d_toxin = -k * toxin
    d_phase = (k * toxin * eff) - (0.05 * phase)
    return [d_toxin, d_phase]

t = np.linspace(0, 100, 6)
k_rate = 0.08
efficiency = 0.92 
initial_state = [1.0, 0.0]
results = odeint(system_dynamics, initial_state, t, args=(k_rate, efficiency))

# Manual table formatting to avoid pandas dependency
header = f"{'Time_s':<10} | {'Toxin_Conc':<12} | {'Phase_Rad':<12} | {'QCSE_Effect':<12} | {'Stability':<10}"
print(header)
print("-" * len(header))

for i in range(len(t)):
    row = f"{t[i]:<10.2f} | {results[i, 0]:<12.4f} | {results[i, 1]:<12.4f} | {results[i, 1] * 0.45:<12.4f} | {np.exp(-0.01 * t[i]):<10.4f}"
    print(row)

# SMILES representation for the degrading polymer-QD interface
smiles_interface = "[As]In1[As]2[In]1[As]2.C1(C=CC=CC1)CC(C)CC"
print(f"\nInterface Molecule SMILES: {smiles_interface}")
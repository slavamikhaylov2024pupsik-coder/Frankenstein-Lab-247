import numpy as np
from scipy.integrate import odeint

# Simulation of the dissipative energy cycle: dE/dt = Gain(Degradation) - Loss(Resistance)
def model(y, t, alpha, beta):
    E, S = y # Energy in resonator, Structural integrity
    dE = alpha * (1 - S) - 0.1 * E
    dS = -beta * E # Energy accelerates degradation
    return [dE, dS]

t = np.linspace(0, 100, 7)
solution = odeint(model, [1.0, 1.0], t, args=(0.5, 0.05))

# Calculate metrics manually to avoid pandas dependency
energy = solution[:, 0]
integrity = solution[:, 1]
efficiency = 94.9 * (energy / np.max(energy))

# Print table header
print(f"{'Time_ns':<10} | {'Energy_pJ':<12} | {'Integrity':<12} | {'Efficiency_%':<12}")
print("-" * 55)

# Print rows
for i in range(len(t)):
    print(f"{t[i]:<10.2f} | {energy[i]:<12.4f} | {integrity[i]:<12.4f} | {efficiency[i]:<12.2f}")

# SMILES representation of the active interfacial degradation agent
smiles_catalyst = "O=[Cr]1([As]2[As]1[As]2)=O" 
print(f"\nActive Catalyst SMILES: {smiles_catalyst}")
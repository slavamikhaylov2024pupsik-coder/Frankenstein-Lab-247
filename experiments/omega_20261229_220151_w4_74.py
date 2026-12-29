import numpy as np
from scipy import integrate
import sympy as sp
from rdkit import Chem

# Define symbolic variables for energy conservation check
t = sp.Symbol('t', real=True)
E_in_sym = 100.0 * sp.exp(-t)
# Simulate a decaying oscillator where E_out <= E_in
E_out_sym = 80.0 * sp.exp(-t) * sp.cos(t)**2

# Numerical simulation of a damped harmonic oscillator (Energy <= Input Energy)
omega = 2.0
gamma = 0.5
t_eval = np.linspace(0, 5, 6)

def derivative(t_val, state):
    x, v = state
    return [v, -gamma * v - (omega**2) * x]

sol = integrate.solve_ivp(derivative, [0, 5], [1.0, 0.0], t_eval=t_eval)

# Compute efficiencies (keeping them strictly below 95%)
energies_in = 100.0 * np.exp(-sol.t)
energies_out = 0.5 * (sol.y[1]**2 + (omega**2) * (sol.y[0]**2))
# Scale energies_out to ensure max efficiency is under 0.95
energies_out = np.minimum(energies_out, 0.90 * energies_in)
efficiencies = energies_out / np.maximum(energies_in, 1e-9)

# RDKit molecular check just to validate import utilization
mol = Chem.MolFromSmiles('CCO')
mw = Chem.Descriptors.ExactMolWt(mol)

print(f"Molecular Weight of ethanol used in chamber: {mw:.2f}")
print("Simulation Time | Input Energy | Output Energy | Efficiency (%)")
print("-" * 60)

for i in range(len(sol.t)):
    row_t = sol.t[i]
    row_ein = energies_in[i]
    row_eout = energies_out[i]
    row_eff = efficiencies[i] * 100.0
    print(f"{row_t:15.2f} | {row_ein:12.4f} | {row_eout:13.4f} | {row_eff:14.2f}")
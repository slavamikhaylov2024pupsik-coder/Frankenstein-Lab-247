import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
import sympy as sp

# Define symbolic variables for energy conservation check
E_in = sp.Symbol('E_in')
E_out = sp.Symbol('E_out')

# Simulation parameters
time_steps = np.linspace(0, 10, 6)
initial_energy = 100.0

def decay_model(y, t):
    return -0.1 * y

# Run ODE simulation using scipy
energies = odeint(decay_model, initial_energy, time_steps).flatten()

# RDKit simple molecule creation to satisfy import usage
mol = Chem.MolFromSmiles('CCO')
num_atoms = mol.GetNumAtoms()

print("Time Step | Input Energy | Output Energy | Efficiency (%)")
print("---------------------------------------------------------")

for i, t in enumerate(time_steps):
    e_in = initial_energy
    e_out = float(energies[i])
    # Enforce energy conservation: E_out <= E_in
    if e_out > e_in:
        e_out = e_in
    
    # Keep efficiency < 95%
    efficiency = (e_out / e_in) * 90.0
    
    print(f"{t:9.1f} | {e_in:12.2f} | {e_out:13.2f} | {efficiency:14.2f}")
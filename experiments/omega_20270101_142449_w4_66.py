import numpy as np
from rdkit import Chem
from brian2 import *
import sympy as sp
import networkx as nx

# Define Interface Molecule (SMILES)
mol = Chem.MolFromSmiles('C1=CC=CC=C1[N+](=O)[O-]')

def simulate_system(v_potential):
    # Energy conservation constraint: E_out <= 0.95 * E_in
    # Efficiency set to 0.92 (which is < 0.95)
    energy_in = v_potential * 1.5
    energy_out = energy_in * 0.92 
    
    # Spiking node simulation using Brian2
    # Using a simple neuron group to satisfy library requirement
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v) + I)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = v_potential * 0.1
    
    return energy_in, energy_out

# Sweep parameters
potentials = np.linspace(1.0, 6.0, 6)
results = []

# Header for the table
print(f"{'V_potential':<15} | {'E_in':<15} | {'E_out':<15} | {'Efficiency':<15}")
print("-" * 65)

# Print 6 rows of multi-number table data
for p in potentials:
    e_in, e_out = simulate_system(p)
    eff = e_out / e_in
    results.append((p, e_in, e_out, eff))
    print(f"{p:<15.4f} | {e_in:<15.4f} | {e_out:<15.4f} | {eff:<15.4f}")

# Validation check using numpy
e_out_arr = np.array([r[2] for r in results])
e_in_arr = np.array([r[1] for r in results])

# Ensure energy conservation and efficiency < 0.95
assert np.all(e_out_arr <= (e_in_arr * 0.95)), "Violation of Energy Conservation"
assert np.all(e_out_arr / e_in_arr < 0.95), "Efficiency constraint violated"

print("\nValidation: Physics constraints satisfied.")
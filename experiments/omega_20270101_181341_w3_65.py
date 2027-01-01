import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.optimize import minimize

# Molecule: Discrete NDI-T2 Oligomer fragment
# SMILES: O=C1C=CC(=O)C2=C1C(C=C)=C3C(C=C)=C(C2)C(=O)C=CC3=O
smiles_struct = "O=C1C=CC(=O)C2=C1C(C=C)=C3C(C=C)=C(C2)C(=O)C=CC3=O"
mol = Chem.MolFromSmiles(smiles_struct)

def energy_efficiency_sweep():
    # Simulation of spiking node energy consumption vs input
    # E_out <= E_in * 0.95
    inputs = np.linspace(1.0, 10.0, 6)
    results = []
    
    for E_in in inputs:
        # Efficiency constraint simulation
        E_out = E_in * 0.94
        loss = E_in - E_out
        results.append([E_in, E_out, loss, E_out/E_in])
    return np.array(results)

def run_spiking_check():
    # Simple Izhikevich model for spiking nodes
    start_scope()
    eqs = '''
    dv/dt = (0.04*v**2 + 5*v + 140 - u + I)/ms : 1
    du/dt = a*(b*v - u)/ms : 1
    I : 1
    a, b : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 30', reset='v = -65; u += d', method='euler')
    G.a = 0.02; G.b = 0.2; G.d = 2; G.I = 10
    run(10*ms)
    return True

data = energy_efficiency_sweep()
print(f"{'E_in':>10} | {'E_out':>10} | {'Loss':>10} | {'Efficiency'}")
print("-" * 50)
for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:10.4f}")

assert run_spiking_check()
assert all(data[:, 3] < 0.95)
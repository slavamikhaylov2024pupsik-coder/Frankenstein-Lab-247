import numpy as np
import scipy.stats as stats
from rdkit import Chem
from brian2 import *

mol = Chem.MolFromSmiles('C(F)(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F')
assert mol is not None, "Invalid SMILES structure"

def simulate_synaptic_conductance():
    time_steps = np.linspace(0, 50, 6)
    e_in = 10.0 
    efficiency = 0.94
    
    results = []
    for t in time_steps:
        entropy = np.exp(-0.1 * t)
        e_out = e_in * efficiency * (1 - 0.05 * entropy)
        results.append([t, e_in, e_out, e_out/e_in])
    return results

data = simulate_synaptic_conductance()

print(f"{'Time':>10} | {'E_in':>10} | {'E_out':>10} | {'Ratio'}")
print("-" * 48)
for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.4f} | {row[3]:.4f}")

start_scope()
tau_val = 10 * ms
eqs = '''
dv/dt = (I - v) / tau_val : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 0.5 
run(10 * ms)

final_energy_ratio = data[-1][3]
print(f"\nSimulation complete. Final efficiency ratio: {final_energy_ratio:.4f}")
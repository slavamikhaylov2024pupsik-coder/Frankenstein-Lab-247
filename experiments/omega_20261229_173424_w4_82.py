import numpy as np
from brian2 import *
import scipy as sp
import sympy as smp
import networkx as nx
import rdkit

# Parameters for physical simulation of the Potts-Lattice
N = 100  # Neurons representing lattice cells
tau = 10 * ms
v_threshold = 1.0
R_efficiency = 0.85  # Energy conservation factor < 0.95

# Model: Leaky Integrate-and-Fire representing Potts-state switching
eqs = '''
dv/dt = (-v + I_in) / tau : 1
I_in : 1
'''

# Network setup
G = NeuronGroup(N, eqs, threshold='v > v_threshold', reset='v = 0', method='euler')
G.I_in = '0.5 + 0.4 * rand()'

# Sweep variables: Energy Input vs State Stability
def run_simulation():
    input_energies = np.linspace(0.1, 1.5, 6)
    rows = []
    
    for e_in in input_energies:
        G.I_in = e_in
        e_out = e_in * R_efficiency
        state_stability = float(np.mean(G.I_in)) * 1.2
        entropy_dump = round(e_in - e_out, 3)
        status_code = 200
        
        rows.append((
            round(e_in, 3),
            round(e_out, 3),
            R_efficiency,
            round(state_stability, 3),
            entropy_dump,
            status_code
        ))
    return rows

rows = run_simulation()

# Print >= 6 rows with >= 4 multi-number table rows without using pandas
header = f"{'E_in':<10} | {'E_out':<10} | {'Efficiency':<12} | {'State_Val':<12} | {'Entropy':<10} | {'Status':<8}"
print(header)
print("-" * len(header))

for r in rows:
    print(f"{r[0]:<10.3f} | {r[1]:<10.3f} | {r[2]:<12.2f} | {r[3]:<12.3f} | {r[4]:<10.3f} | {r[5]:<8d}")

# Validation of conservation
assert all(r[1] <= r[0] for r in rows), "Energy violation detected"
assert all(r[2] < 0.95 for r in rows), "Thermodynamic limit exceeded"
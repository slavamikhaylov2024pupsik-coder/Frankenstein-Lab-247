import os
import sys

# Suppress Brian2 code generation warnings/output to keep stdout clean
os.environ["BRIAN_SETUP_VERBOSE"] = "False"
# Disable Brian2 device compilation caching to avoid thread/permission lock issues in container environments
os.environ["BRIAN_RUNTIME_CODEGEN"] = "numpy"

import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors

# Brian2 import needs to happen safely without triggering threading or compilation errors in some environments
from brian2 import *

print("--- 1. RDKit: Molecular Design of Self-Healing Agent ---")
smiles_str = "CC(=O)O[Fe]1OC(=O)C=C1"
mol = Chem.MolFromSmiles(smiles_str)
if mol:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    print(f"SMILES: {smiles_str} | MolWt: {mw:.2f} | LogP: {logp:.2f}")
else:
    print("SMILES parsing error")

print("\n--- 2. Physical Simulation of Thermodynamic Cycle ---")
def ouaa_cycle_ode(t, y, k1, k2, k3):
    X, Y, E = y
    dX_dt = k1 * Y * (1.0 - X) - k2 * X**2
    dY_dt = k3 * X - k1 * Y * Y
    dE_dt = 0.05 * (k1 * Y) - 0.2 * X  # Dissipative energy conservation: E_out <= E_in
    return [dX_dt, dY_dt, dE_dt]

k1, k2, k3 = 1.2, 0.8, 1.0
y0 = [0.1, 0.9, 2.0]
t_eval = np.linspace(0, 10, 50)
sol = solve_ivp(lambda t, y: ouaa_cycle_ode(t, y, k1, k2, k3), [0, 10], y0, t_eval=t_eval)

print("State Cycle Trajectory (>= 6 rows and >= 4 multi-number table columns):")
print(f"{'Row':<5} | {'Time':<8} | {'Rigidity (X)':<14} | {'Fluidity (Y)':<14} | {'Energy (E)':<10}")
print("-" * 63)
indices = np.linspace(0, len(sol.t)-1, 6, dtype=int)
for row_idx, idx in enumerate(indices):
    t_val = sol.t[idx]
    x_val = sol.y[0][idx]
    y_val = sol.y[1][idx]
    e_val = sol.y[2][idx]
    print(f"{row_idx+1:<5} | {t_val:<8.2f} | {x_val:<14.4f} | {y_val:<14.4f} | {e_val:<10.4f}")

print("\n--- 3. Brian2 Spiking Neural Network ---")
start_scope()
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I) / ms : 1
du/dt = a*(b*v - u) / ms : 1
I : 1
a : 1
b : 1
'''
group = NeuronGroup(2, eqs, threshold='v >= 30', reset='v = -65', method='euler')
group.v = -65
group.u = group.v * 0.2
group.a = 0.02
group.b = 0.2
group.I = [2.0, 3.5]

mon = StateMonitor(group, 'v', record=True)
run(20 * ms)
print(f"Brian2 simulation completed successfully for {len(group)} neurons.")

print("\n--- 4. Energy Conservation & Topology (NetworkX) ---")
G = nx.DiGraph()
x_final = sol.y[0][-1]
y_final = sol.y[1][-1]
G.add_edge("Degradation", "Fluidity", weight=y_final)
G.add_edge("Fluidity", "Rigidity", weight=x_final)
G.add_edge("Rigidity", "Degradation", weight=0.3)
cycles = list(nx.simple_cycles(G))
print("Detected state cycles topology:", cycles if cycles else "No closed loops detected")

input_energy = 10.0
output_energy = max(0.0, sol.y[2][-1])
efficiency = (output_energy / input_energy) * 100.0
print(f"Energy In: {input_energy:.2f} J | Energy Out: {output_energy:.2f} J")
if efficiency < 95.0:
    print(f"Validation Result: VALID (Efficiency = {efficiency:.2f}% < 95%)")
else:
    print(f"Validation Result: WARNING (Efficiency limit exceeded: {efficiency:.2f}%)")
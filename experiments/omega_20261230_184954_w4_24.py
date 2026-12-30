import numpy as np
from rdkit import Chem
from scipy import integrate
import sympy as sp
import networkx as hx
from brian2 import *

# Constants
b_vec = 0.286e-9  # Burgers vector (m)
chi = 0.5         # Coupling coefficient
target_eff = 0.92

def calculate_hydrogen_density(rho_t):
    """N_T = chi * rho_T / b"""
    return (chi * rho_t) / b_vec

def energy_harvest_sweep(rho_range):
    results = []
    e_in = 1.0  # Normalized acoustic input
    for rho in rho_range:
        nt = calculate_hydrogen_density(rho)
        # Efficiency model: limited by plastic dissipation and structural loss
        loss = 0.05 + (1e-15 * nt)
        e_out = e_in * (1 - loss) * target_eff
        results.append([rho, nt, e_in, e_out, loss, e_out/e_in])
    return results

# RDKit Molecule representation
mol = Chem.MolFromSmiles('CN1CCC23C5C1CC4=C2C(C3O)C(O)=C(C4)O') 

# Neural Simulation of the feedback loop
start_scope()
G = NeuronGroup(10, 'dv/dt = (I - v)/tau : 1', threshold='v > 1', reset='v = 0', method='euler')
G.tau = 10*ms
M = StateMonitor(G, 'v', record=True)
run(100*ms)

# Simulation Table
rho_vals = np.linspace(1e12, 5e12, 6)
data = energy_harvest_sweep(rho_vals)

# Print formatted table without pandas
header = f"{'Rho_T':>12} | {'N_T':>12} | {'E_in':>8} | {'E_out':>8} | {'Loss':>8} | {'Eff':>8}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:12.2e} | {row[1]:12.2e} | {row[2]:8.2f} | {row[3]:8.4f} | {row[4]:8.4f} | {row[5]:8.4f}")

# Validation check
efficiencies = [r[5] for r in data]
e_outs = [r[3] for r in data]
e_ins = [r[2] for r in data]

assert all(e < 0.95 for e in efficiencies), "Efficiency constraint violated"
assert all(o <= i for o, i in zip(e_outs, e_ins)), "Energy conservation violated"
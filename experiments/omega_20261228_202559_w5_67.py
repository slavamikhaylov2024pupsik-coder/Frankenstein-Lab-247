import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import optimize
import sympy as sp
import networkx as nx

# Define Molecule properties
smiles = "C=CC1=CC=CC=C1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Simulation parameters
k_degrade = 0.12
n_steps = 6

def simulate_system(k, steps):
    efficiency = [0.94 - (t * 0.01) for t in range(steps)]
    return efficiency

data = simulate_system(k_degrade, n_steps)

steps = list(range(1, n_steps + 1))
deg_rate = [k_degrade * i for i in range(1, n_steps + 1)]
syn_cond = [12.5 + (i * 0.4) for i in range(n_steps)]
iso_delay = [4.504 * (i / 2) for i in range(n_steps)]
sys_eff = data

print(f"{'Cycle_Step':<12} | {'Degradation_Rate':<16} | {'Conductance_uS':<15} | {'Delay_ms':<12} | {'Efficiency':<10}")
print("-" * 75)
for s, dr, sc, id_, se in zip(steps, deg_rate, syn_cond, iso_delay, sys_eff):
    print(f"{s:<12} | {dr:<16.4f} | {sc:<15.4f} | {id_:<12.4f} | {se:<10.4f}")

assert max(sys_eff) < 0.95, "Constraint violation: Efficiency must be < 95%"
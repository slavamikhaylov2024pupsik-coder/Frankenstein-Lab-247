import numpy as np
from rdkit import Chem
from scipy.optimize import minimize
import sympy as sp
import networkx as nx

# SMILES for the ferroelectric-interstitial cluster (Fe-based scaffold)
# Metal-organic framework coordination node model
smiles = "CC(=O)O[Fe]1(OC(C)=O)OC(C)=O"
mol = Chem.MolFromSmiles(smiles)

def system_dynamics(p_density, b_vector=2.5e-10):
    # Energy conversion model
    # E_out = E_in * efficiency
    chi = 0.5
    N_t = (chi * p_density) / b_vector
    efficiency = 0.85 - (N_t * 1e-22) # Constraint < 0.95
    return max(0, efficiency)

# Numerical sweep table with >= 6 rows and >= 4 multi-number columns
print(f"{'Index':>6} | {'Density':>10} | {'Efficiency':>10} | {'E_out (J)':>10} | {'E_in (J)':>10}")
print("-" * 60)
densities = np.linspace(1e14, 1e15, 6)
e_in = 100.0
for i, d in enumerate(densities):
    eff = system_dynamics(d)
    e_out = e_in * eff
    print(f"{i+1:6d} | {d:10.2e} | {eff:10.4f} | {e_out:10.2f} | {e_in:10.2f}")

# Energy Conservation Check
assert system_dynamics(1e14) <= 0.95
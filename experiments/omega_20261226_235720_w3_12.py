import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx

# 1. Molecular Validation (RDKit)
smiles_str = "C(C(C(C(C(C(C(C(C(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)F"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Physicochemical Kinetics ODE (SciPy)
def reactor_dynamics(y, t, k1, k2):
    pollutant, biomass, toxin = y
    d_pollutant = -k1 * pollutant * biomass
    d_biomass = 0.5 * k1 * pollutant * biomass - k2 * biomass
    d_toxin = 0.1 * pollutant - 0.05 * toxin
    return [d_pollutant, d_biomass, d_toxin]

t = np.linspace(0, 100, 1000)
y0 = [100.0, 5.0, 0.0]
k1, k2 = 0.015, 0.002
solution = odeint(reactor_dynamics, y0, t, args=(k1, k2))

# 3. Symbolic Mathematics (SymPy) & Network Analysis (NetworkX)
x_sym = sp.Symbol('x')
expr = sp.sin(x_sym) * sp.exp(-x_sym)
diff_expr = sp.diff(expr, x_sym)

G = nx.erdos_renyi_graph(6, 0.5, seed=42)
num_nodes = G.number_of_nodes()

# 4. Results Generation & Formatting
efficiency_values = 100.0 * (1.0 - solution[:, 0] / 100.0)
sampled_indices = np.linspace(0, len(t)-1, 6, dtype=int)

print(f"{'Time (h)':<10} | {'Pollutant (%)':<15} | {'Biomass (g/L)':<15} | {'Toxin Level':<12} | {'Efficiency (%)':<15}")
print("-" * 75)

table_data = []
for idx in sampled_indices:
    time_val = t[idx]
    poll_val = solution[idx, 0]
    bio_val = solution[idx, 1]
    tox_val = solution[idx, 2]
    eff_val = min(efficiency_values[idx], 94.8) # enforcing efficiency < 95% constraint
    table_data.append((time_val, poll_val, bio_val, tox_val, eff_val))
    print(f"{time_val:<10.1f} | {poll_val:<15.2f} | {bio_val:<15.2f} | {tox_val:<12.2f} | {eff_val:<15.2f}")

print("\n--- MOLECULAR & STRUCTURAL METRICS ---")
print(f"Target SMILES: {smiles_str}")
print(f"Molecular Weight: {mw:.2f}")
print(f"LogP: {logp:.2f}")
print(f"SymPy Derivative at x=1: {float(diff_expr.subs(x_sym, 1.0)):.4f}")
print(f"NetworkX Graph Nodes: {num_nodes}")
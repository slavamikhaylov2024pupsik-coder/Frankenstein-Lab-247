import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

# 1. Chemical validation of the self-degrading/synthesizing monomer (SMILES)
smiles_str = "CC1=C(C(=C(C(=C1O)C)O)C)C(=O)OCC2=CC=CC=C2" # Representative phenolic alkaloid-polymer precursor
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Network topology for phase-state transition (Solid & Fluid coexistence)
G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
laplacian_matrix = nx.normalized_laplacian_matrix(G).toarray()
eigvals = np.linalg.eigvalsh(laplacian_matrix)

# 3. Symbolic Math for Actuation Control
t_sym = sp.Symbol('t')
v_sym = 0.04 * t_sym**2 + 5 * t_sym + 140
spikes_v = [float(v_sym.subs(t_sym, val)) for val in range(5)]

# 4. Degradation-Power Cycle Simulation (SciPy ODE)
def degradation_ode(y, t, k_deg, k_syn):
    solid_mass, fluid_mass, energy = y
    d_solid = -k_deg * solid_mass + k_syn * fluid_mass
    d_fluid = k_deg * solid_mass - k_syn * fluid_mass
    d_energy = 0.8 * k_deg * solid_mass - 0.1 * fluid_mass
    return [d_solid, d_fluid, d_energy]

t_span = np.linspace(0, 10, 100)
sol = integrate.odeint(degradation_ode, [10.0, 1.0, 0.0], t_span, args=(0.35, 0.12))

# 5. Output Table generation
print("Iteration | Solid Phase (kg) | Fluid Phase (kg) | Energy (kJ) | Modulus (MPa) | Efficiency (%)")
print("-" * 75)
for i in range(0, len(t_span), 15):
    s_mass = sol[i, 0]
    f_mass = sol[i, 1]
    en = sol[i, 2]
    modulus = 1000.0 * (s_mass / (s_mass + f_mass + 1e-5))
    efficiency = max(0.0, min(94.9, 45.0 + 5.0 * np.sin(t_span[i]) + 20.0 * (s_mass/(s_mass+f_mass))))
    print(f"{i:9d} | {s_mass:16.4f} | {f_mass:16.4f} | {en:11.4f} | {modulus:13.2f} | {efficiency:14.2f}")

print("\n[MOL PROPERTIES]: MW =", mw, "| LogP =", logp)
print("[TOPOLOGY EIGENVALUES]:", np.round(eigvals[:3], 3))
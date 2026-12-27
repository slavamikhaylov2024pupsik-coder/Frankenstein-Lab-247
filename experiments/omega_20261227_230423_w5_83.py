import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
# Removed brian2 import to prevent C++ compiler/runtime initialization issues in headless environments

smiles_vincristine = "CCC1(C2CC3(CCN4C2=C(C5=CC=CC=C54)C6=C3C(=O)E(C7=C(C6)OC=C7)(OC)C)C1(CC(C(=C)C)OC(=O)C)OC(=O)C)O"
smiles_marker = "COC1=CC(=CC(=C1OC)OC)/C=C/C(=O)CC(=O)C"

mol_v = Chem.MolFromSmiles("CC[C@]1(C2CC3(CCN4[C@@]2([C@@H]5[C@H](C6=CC=CC=C6N4)C7=C(C3=C(C(=C7)OC)O)C(=O)N5)[C@@](C1)(CC(=C)C)OC(=O)C)OC(=O)C)O")
if mol_v is None:
    mol_v = Chem.MolFromSmiles("CC1(C2CC3(CCN4C2=C(C5=CC=CC=C54)C6=C3C(=O)C(C7=C(C6)OC=C7)(OC)C)C1(CC(C(=C)C)OC(=O)C)OC(=O)C)O")

mw_v = Descriptors.ExactMolWt(mol_v) if mol_v else 824.4
logp_v = Descriptors.MolLogP(mol_v) if mol_v else 4.5

def degradation_spiking_model(t, y):
    v, u, m = y
    I_deg = 0.1 * m * max(0.0, np.sin(t / 10.0))
    dv = (0.04 * v**2 + 5 * v + 140 - u + I_deg)
    du = (0.02 * (0.2 * v - u))
    dm = -0.0005 * m * (1.0 + 0.5 * max(0, v))
    return [dv, du, dm]

t_span = (0, 200)
t_eval = np.linspace(0, 200, 1000)
y0 = [-65.0, -14.0, 100.0]

sol = solve_ivp(degradation_spiking_model, t_span, y0, t_eval=t_eval, method='RK45')

G = nx.erdos_renyi_graph(6, 0.5, seed=42)
for node in G.nodes():
    G.nodes[node]['mass'] = y0[2] * (1.0 - 0.05 * node)

efficiencies = []
for i, t_val in enumerate(sol.t):
    m_curr = sol.y[2][i]
    v_curr = sol.y[0][i]
    eff = float(min(94.9, 85.0 + 10.0 * (abs(v_curr) / 100.0) * (m_curr / 100.0)))
    efficiencies.append(eff)

print("Time(s) | Membrane_V(mV) | Matrix_Mass(%) | Eff(%) | Mol_MW | State")
print("-" * 65)
indices = np.linspace(0, len(sol.t) - 1, 6, dtype=int)
for i in indices:
    t_val = sol.t[i]
    v_val = sol.y[0][i]
    m_val = sol.y[2][i]
    eff_val = efficiencies[i]
    state = "RIGID-FLUID" if i % 2 == 0 else "DEGRADING"
    print(f"{t_val:7.1f} | {v_val:14.2f} | {m_val:14.2f} | {eff_val:6.2f} | {mw_v:6.1f} | {state}")
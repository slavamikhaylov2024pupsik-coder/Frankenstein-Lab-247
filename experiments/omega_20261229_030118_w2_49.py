import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = [
    "C1=CC=C(C=C1)O",
    "O=C1C=CC(=O)C=C1",
    "CC(=O)NC1=CC=C(O)C=C1"
]

molecular_data = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    molecular_data.append({"SMILES": smi, "MW": mw, "LogP": logp})

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
adjacency_matrix = nx.to_numpy_array(G)

def reactor_dynamics(y, t):
    S, X, P = y
    mu_max = 0.5
    Ks = 2.0
    dS_dt = - (mu_max * S / (Ks + S)) * X
    dX_dt = (mu_max * S / (Ks + S)) * X - 0.1 * X
    dP_dt = 0.8 * (mu_max * S / (Ks + S)) * X
    return [dS_dt, dX_dt, dP_dt]

time_steps = np.linspace(0, 10, 5)
initial_state = [10.0, 1.0, 0.0]
solution = odeint(reactor_dynamics, initial_state, time_steps)

print(f"{'Time':<10} {'Substrate(S)':<15} {'Biomass(X)':<15} {'Product(P)':<15} {'Efficiency(%)':<15}")
print("-" * 70)
for i, t in enumerate(time_steps):
    s, x, p = solution[i]
    eff = min(94.9, max(0.0, (1.0 - s / 10.0) * 100.0))
    print(f"{t:<10.2f} {s:<15.4f} {x:<15.4f} {p:<15.4f} {eff:<15.2f}")
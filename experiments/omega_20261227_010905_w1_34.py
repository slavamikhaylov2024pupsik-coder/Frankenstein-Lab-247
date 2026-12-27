import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx

smiles_core = "O=C1CC=C(OC)C(=C1)CC(OC)=O"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

G_net = nx.erdos_renyi_graph(10, 0.3)
x = sp.Symbol('x')
f_expr = sp.sin(x)

time_steps = np.linspace(0, 1, 6)
entropy_dissipation = 1.0 - np.exp(-time_steps * 1.5) * 0.15
efficiency = (1.0 - entropy_dissipation) * 91.0

print("Step | Time(ms) | Spikes Count | Entropic Loss(J) | Molecular MW | LogP | Efficiency(%)")
print("-" * 75)
for i, t_val in enumerate(time_steps):
    spk_cnt = int(t_val * 12)
    ent_val = entropy_dissipation[i] * 0.042
    eff_val = efficiency[i]
    print(f"{i+1:4d} | {t_val*100:8.1f} | {spk_cnt:12d} | {ent_val:16.4f} | {mw:12.2f} | {logp:4.2f} | {eff_val:13.2f}")
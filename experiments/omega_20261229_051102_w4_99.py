import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = [
    "OC1=CC(O)=C2C(=O)C=C(OC2=C1)C3=CC=CC=C3", 
    "COC1=CC(=CC(=C1O)C(=O)/C=C/C2=CC=CC=C2)OC" 
]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_list = [Descriptors.MolWt(m) for m in molecules]
logp_list = [Descriptors.MolLogP(m) for m in molecules]

def neuronal_model(y, t, I):
    v = y[0]
    tau = 0.01
    dvdt = (-v + I) / tau
    return [dvdt]

t = np.linspace(0, 0.05, 5)
v_traces = []
for i in range(100):
    sol = odeint(neuronal_model, [0.0], t, args=(0.5 + i * 0.015,))
    v_traces.append(sol[-1, 0])

G = nx.erdos_renyi_graph(100, 0.1, seed=42)
centrality = nx.degree_centrality(G)

cycles = np.arange(1, 7)
rigidity = np.array([0.95, 0.82, 0.68, 0.55, 0.40, 0.88])
fluidity = np.array([0.05, 0.18, 0.32, 0.45, 0.60, 0.12])
degradation_energy = rigidity * 12.4 + fluidity * 8.1
efficiency = np.clip(100.0 - (degradation_energy * 2.5), 65.0, 92.5)

print(f"{'Cycle':<8}{'Rigidity':<10}{'Fluidity':<10}{'Deg_Energy':<14}{'MW_Da':<10}{'Efficiency':<12}")
for i in range(len(cycles)):
    mw_val = mw_list[i % len(mw_list)]
    print(f"{cycles[i]:<8}{rigidity[i]:<10.2f}{fluidity[i]:<10.2f}{degradation_energy[i]:<14.2f}{mw_val:<10.2f}{efficiency[i]:<12.2f}")
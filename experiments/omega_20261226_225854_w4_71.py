import numpy as np
import networkx as numpy_net
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = [
    "C(=C)(C)C(=O)OCC(F)(F)C(F)(F)F", 
    "CCOCC(C)O",                     
    "CC(=O)OC1=CC=CC=C1C(=O)O",       
    "C1CO1",                         
    "FC(F)(F)C(F)(F)F",              
    "CCO"                            
]

mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_vals = [Descriptors.MolWt(m) for m in mols]
logp_vals = [Descriptors.MolLogP(m) for m in mols]

np.random.seed(42)
spikes = np.random.poisson(lam=3, size=6)

G = numpy_net.erdos_renyi_graph(6, 0.5, seed=42)
for i, node in enumerate(G.nodes()):
    G.nodes[node]['mw'] = mw_vals[i]
    G.nodes[node]['spikes'] = int(spikes[i])

efficiency_metrics = []
for i in range(6):
    base_eff = 85.0 - (mw_vals[i] / 100.0) + (G.nodes[i]['spikes'] * 1.5)
    constrained_eff = min(max(base_eff, 45.0), 94.5)
    efficiency_metrics.append(constrained_eff)

print("Node | SMILES       | MolWt  | LogP  | Spikes_Generated | Cycle_Efficiency_%")
print("-" * 72)
for i in range(6):
    print(f"{i}    | {smiles_list[i][:12]:12s} | {mw_vals[i]:6.2f} | {logp_vals[i]:5.2f} | {G.nodes[i]['spikes']:16d} | {efficiency_metrics[i]:18.2f}")
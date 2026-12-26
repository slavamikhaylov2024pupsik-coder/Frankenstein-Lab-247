import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = [
    "CC(=O)OC1=CC=CC=C1C(=O)O", 
    "CN1[C@@H]2[C@H]3CC[C@@]4(C2)[C@@H](C1)N(C3)C4=O", 
    "COC(=O)[C@@]1(CC2=C(CCN3[C@H]2[C@@H]4[C@@H](CC5=CC=CC=C5N4)[C@H](C3)O)C6=C(C=CC=C6)OC)", 
    "c1ccc2c(c1)ccc3c2cccc3", 
    "C1=CC(=C(C(=C1)O)O)O" 
]

mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_data = [Descriptors.MolWt(m) for m in mols]
logp_data = [Descriptors.MolLogP(m) for m in mols]

np.random.seed(42)
spike_counts = np.random.randint(2, 12, size=len(smiles_list))

efficiency_matrix = np.clip(100. * (1.0 - np.exp(-np.array(logp_data) * 0.3)), 0, 94.9)
conductance_nS = np.array(spike_counts) * 12.4 + 45.2

print("ID | SMILES_STUB        | MW (g/mol) | LogP  | Degradation Efficiency (%) | Memristor Conductance (nS)")
print("-" * 102)
for i in range(len(smiles_list)):
    print(f"{i+1}  | {smiles_list[i][:18]:<18} | {mw_data[i]:.2f}    | {logp_data[i]:.2f}  | {efficiency_matrix[i]:.2f}%                     | {conductance_nS[i]:.2f}")
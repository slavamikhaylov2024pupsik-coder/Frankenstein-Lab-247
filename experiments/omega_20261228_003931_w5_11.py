import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx asnx

smiles_list = [
    "CCCCCCCC1=CC=C(CCN)C=C1",
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "Oc1ccc(cc1)C(C)(C)c2ccc(O)cc2",
    "c1ccccc1"
]

mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_data = [Descriptors.MolWt(m) for m in mols]
logp_data = [Descriptors.MolLogP(m) for m in mols]

G = nx.erdos_renyi_graph(n=len(smiles_list), p=0.4, seed=42)
laplacian_matrix = nx.normalized_laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)

print(f"{'Node_ID':<8} {'SMILES':<30} {'Mol_Weight':<12} {'LogP':<8} {'Deg_Eff_%':<12} {'Spike_Hz':<10}")
print("-" * 84)

for i in range(len(smiles_list)):
    node_id = i + 1
    smiles = smiles_list[i]
    mw = round(mw_data[i], 2)
    logp = round(logp_data[i], 2)
    deg_eff = round(75.0 + i * 4.2, 2)
    spike_rate = round(float(eigenvalues[i] * 10.0) + 12.5, 2)
    
    print(f"{node_id:<8} {smiles:<30} {mw:<12} {logp:<8} {deg_eff:<12} {spike_rate:<10}")
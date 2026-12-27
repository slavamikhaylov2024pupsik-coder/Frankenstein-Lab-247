import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.spatial import distance

smiles_list = [
    "CCO",
    "CC(=O)O",
    "c1ccccc1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"
]

results = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    results.append([smi, mw, logp])

coords = np.array([[r[1], r[2]] for r in results])
dist_matrix = distance.cdist(coords, coords, metric='euclidean')

print(f"{'SMILES':<30} | {'MolWt':<10} | {'LogP':<10}")
print("-" * 56)
for r in results:
    print(f"{r[0]:<30} | {r[1]:<10.2f} | {r[2]:<10.2f}")
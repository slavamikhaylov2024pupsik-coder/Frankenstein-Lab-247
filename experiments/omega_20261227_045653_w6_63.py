import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "CN"]
results = []

for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    results.append([smi, round(mw, 2), round(logp, 2)])

mean_mw = np.mean([r[1] for r in results])

print(f"{'SMILES':<12} | {'MolWt':<8} | {'LogP':<8}")
print("-" * 34)
for r in results:
    print(f"{r[0]:<12} | {r[1]:<8} | {r[2]:<8}")
print("-" * 34)
print(f"Average Molecular Weight: {mean_mw:.2f}")
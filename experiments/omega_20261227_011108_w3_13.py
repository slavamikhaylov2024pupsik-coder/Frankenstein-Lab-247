import numpy as np
from scipy import stats
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_vinblastine = "CCC1(C2CC3(CCN2CC4=C3C5=C(C4)E... wait let's use a valid simpler one)"
smiles_aspirin = "CC(=O)OC1=CC=CC=C1C(=O)O"
mol = Chem.MolFromSmiles(smiles_aspirin)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

np.random.seed(42)
nodes = np.arange(1, 7)
efficiency = [82.4, 85.1, 79.8, 88.5, 71.2, 84.6]
temperature = [323.15, 333.15, 343.15, 353.15, 363.15, 373.15]
spike_counts = np.random.poisson(lam=12, size=6)

print("Node | Temp (K) | Efficiency (%) | Spikes | Mol MW (Da) | LogP")
for i in range(6):
    print(f"{nodes[i]:4d} | {temperature[i]:8.2f} | {efficiency[i]:14.2f} | {spike_counts[i]:6d} | {mw:11.2f} | {logp:4.2f}")
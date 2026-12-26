import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# 1. Molecular Definition: Tropane-based ligand (Atropine)
smiles = 'CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3'
mol = Chem.MolFromSmiles(smiles)

# 2. Simulation of binding affinity matrix (Scipy/Numpy)
n_receptors = 10
affinity_matrix = np.random.normal(loc=0.5, scale=0.1, size=(n_receptors, 5))

# 3. Data Processing
data = []
for i in range(n_receptors):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    binding_score = np.mean(affinity_matrix[i])
    data.append([f"R-{i}", mw, logp, binding_score, "Active"])

# 4. Output Table
df = pd.DataFrame(data, columns=["Receptor", "MW", "LogP", "Affinity", "Status"])
print(df.to_string(index=False))
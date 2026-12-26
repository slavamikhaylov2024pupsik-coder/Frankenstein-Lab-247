import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "CC(=O)OC1=CC=CC=C1C(=O)O"]
data = []

for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        data.append({"SMILES": smi, "MW": round(mw, 2), "LogP": round(logp, 2)})

df = pd.DataFrame(data)
print(df.to_string(index=False))
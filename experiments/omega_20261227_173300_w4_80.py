import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
import pandas as pd

def simulate_molecular_properties():
    smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "c1ccncc1"]
    data = []
    
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            mol = Chem.AddHs(mol)
            mw = Chem.Descriptors.MolWt(mol)
            logp = Chem.Descriptors.MolLogP(mol)
            data.append({"SMILES": smiles, "MW": round(mw, 2), "LogP": round(logp, 2)})
            
    df = pd.DataFrame(data)
    print(df.to_string(index=False))

if __name__ == "__main__":
    simulate_molecular_properties()
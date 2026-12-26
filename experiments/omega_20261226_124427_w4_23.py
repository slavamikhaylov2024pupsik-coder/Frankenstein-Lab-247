import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

def simulate_molecular_properties():
    smiles_list = ['CCO', 'c1ccccc1', 'CC(=O)O', 'CCN(CC)CC', 'C1CCCCC1']
    data = []
    
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            tpsa = Descriptors.TPSA(mol)
            data.append([smiles, round(mw, 2), round(logp, 2), round(tpsa, 2)])
            
    df = pd.DataFrame(data, columns=['SMILES', 'MolWt', 'LogP', 'TPSA'])
    print(df.to_string(index=False))

if __name__ == "__main__":
    simulate_molecular_properties()
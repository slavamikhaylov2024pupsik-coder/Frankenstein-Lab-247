import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Define chemical structures for conductive polymer backbone
smiles_list = [
    "c1cc(sc1)c2ccsc2",        # Bithiophene
    "c1cc(sc1)c2cc(sc2)c3ccsc3", # Terthiophene
    "C1=CC=C(S1)C2=CC=CS2.O=S(=O)(O)CCOS(=O)(=O)O", # PEDOT:PSS unit
    "c1cc(sc1)c2cc(sc2)c3cc(sc3)c4ccsc4", # Quaterthiophene
    "c1cc(sc1)c2cc(sc2)c3cc(sc3)c4cc(sc4)c5ccsc5" # Quinquethiophene
]

def simulate_conductivity():
    data = []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol:
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            # Simulated conductivity metric based on conjugation length
            conductivity = (i + 1) * 1.52 * np.random.uniform(0.9, 1.1)
            data.append([f"Polymer_{i+1}", mw, logp, conductivity])
    
    df = pd.DataFrame(data, columns=["ID", "MolWt", "LogP", "Conductivity_S_cm"])
    return df

results = simulate_conductivity()
print(results.to_string(index=False))
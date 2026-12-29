import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

def neuron_model(t, y):
    return -y + 1.0

sol = solve_ivp(neuron_model, [0, 50], np.zeros(100), t_eval=np.linspace(0, 50, 10))

smiles_list = [
    "CC(=O)OC1=CC=CC=C1C(=O)O", 
    "c1ccccc1",                 
    "CCO",                      
    "CC(C)O",                   
    "CCN(CC)CC",                
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C" 
]

results = []
for i, s in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    results.append((i, s, mw))

print("Index | SMILES | Molecular Weight")
print("-" * 40)
for idx, smiles, weight in results:
    print(f"{idx} | {smiles} | {weight:.2f}")
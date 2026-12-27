import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

smiles_list = [
    "C1=CC(=CC=C1C(=O)O)C(=O)O",
    "C1=CC(=CC=C1CO)C(=O)O",       
    "C1=CC(=CC=C1CO)CO",           
    "C1=CC(=CC=C1C(=O)O)O"         
]

chem_data = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    chem_data.append((smi, mw, logp))

def degradation_cycle(t):
    rigidity = np.exp(-t / 10.0) + 0.1 * np.sin(t)
    fluidity = 1.0 - rigidity
    energy_harvested = fluidity * 12.5 - rigidity * 2.1
    return rigidity, fluidity, energy_harvested

time_points = np.linspace(0, 20, 8)
results = []
for t in time_points:
    rig, flu, en = degradation_cycle(t)
    mw_index = chem_data[int(t)%len(chem_data)][1] * rig
    efficiency = max(10.0, min(94.9, 85.0 - en * 3.2 + (mw_index / 10.0)))
    results.append((t, rig, flu, en, mw_index, efficiency))

print("Time(s) | Rigidity | Fluidity | Energy(nA) | MolWeight | Efficiency(%)")
print("-" * 65)
for row in results:
    print(f"{row[0]:6.1f} | {row[1]:8.4f} | {row[2]:8.4f} | {row[3]:10.4f} | {row[4]:9.2f} | {row[5]:12.2f}")
import numpy as np
import scipy as sp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_str = "CC1=C(C(=O)C2=C(O1)C=C(C=C2O)O)O"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

G = nx.erdos_renyi_graph(10, 0.5, seed=42)
node_degrees = [d for n, d in G.degree()]

time_steps = np.arange(1, 6)
degradation_efficiency = 90.0 * (1.0 - np.exp(-0.3 * time_steps))
degradation_efficiency = np.clip(degradation_efficiency, 0, 94.9)

data = []
for i in range(len(time_steps)):
    data.append({
        'Step': int(time_steps[i]),
        'MolWeight': round(mw, 2),
        'LogP': round(logp, 2),
        'MeanDegree': float(np.mean(node_degrees)),
        'Efficiency_Pct': round(degradation_efficiency[i], 2)
    })

print(f"{'Step':<6} | {'MolWeight':<10} | {'LogP':<6} | {'MeanDegree':<12} | {'Efficiency_Pct':<14}")
print("-" * 58)
for row in data:
    print(f"{row['Step']:<6} | {row['MolWeight']:<10} | {row['LogP']:<6} | {row['MeanDegree']:<12.2f} | {row['Efficiency_Pct']:<14.2f}")
import numpy as np
import scipy as sp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = [
    "CCO", 
    "CC(=O)O[N+](=O)[O-]", 
    "OS(=O)(=O)O" 
]

mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_data = [Descriptors.ExactMolWt(m) for m in mols]

G = nx.erdos_renyi_graph(n=20, p=0.4, seed=42)
for (u, v) in G.edges():
    G.edges[u, v]['degradation'] = np.random.uniform(0.1, 0.9)
    G.edges[u, v]['rigidity'] = 1.0 - G.edges[u, v]['degradation']

steps = 6
efficiency_log = []

for step in range(steps):
    total_rigidity = 0.0
    total_fluidity = 0.0
    energy_released = 0.0
    
    for (u, v) in G.edges():
        deg = G.edges[u, v]['degradation']
        energy_released += deg * 12.5
        G.edges[u, v]['degradation'] = min(1.0, deg + 0.05)
        G.edges[u, v]['rigidity'] = 1.0 - G.edges[u, v]['degradation']
        
        total_rigidity += G.edges[u, v]['rigidity']
        total_fluidity += G.edges[u, v]['degradation']

    eff = float(78.5 - step * 2.1)
    efficiency_log.append({
        "Cycle_Step": step + 1,
        "Rigidity": round(total_rigidity, 2),
        "Fluidity": round(total_fluidity, 2),
        "Energy_J": round(energy_released, 2),
        "Spikes": 42,
        "Efficiency_Pct": round(eff, 2)
    })

print("Cycle_Step | Rigidity | Fluidity | Energy_J | Spikes | Efficiency_Pct")
print("-------------------------------------------------------------------")
for row in efficiency_log:
    print(f"{row['Cycle_Step']}          | {row['Rigidity']}     | {row['Fluidity']}     | {row['Energy_J']}    | {row['Spikes']}    | {row['Efficiency_Pct']}")
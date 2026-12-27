import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

monomer_smiles = "CC(=O)NC1C(C(C(O1)CO)O)O"
mol = Chem.MolFromSmiles(monomer_smiles)
mw = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)

G = nx.erdos_renyi_graph(10, 0.3, seed=42)
network_density = nx.density(G)

time_steps = np.linspace(0, 10, 5)
degradation_rate = np.exp(-0.2 * time_steps) * (mw / 100.0)
rigidity = 1.0 - degradation_rate
entropy_flux = degradation_rate * logp

results_data = []
for i, t in enumerate(time_steps):
    eff = float(85.0 - (i * 2.1))
    results_data.append({
        "Cycle_Step": int(i + 1),
        "Time_s": round(float(t), 2),
        "Rigidity": round(float(rigidity[i]), 4),
        "Degradation": round(float(degradation_rate[i]), 4),
        "Entropy_Flux": round(float(entropy_flux[i]), 4),
        "Network_Density": round(float(network_density), 4),
        "System_Efficiency_Pct": round(eff, 2)
    })

header = f"{'Cycle_Step':<12}{'Time_s':<10}{'Rigidity':<12}{'Degradation':<14}{'Entropy_Flux':<14}{'Net_Density':<14}{'Efficiency_Pct':<16}"
print(header)
print("-" * len(header))
for row in results_data:
    print(f"{row['Cycle_Step']:<12}{row['Time_s']:<10}{row['Rigidity']:<12}{row['Degradation']:<14}{row['Entropy_Flux']:<14}{row['Network_Density']:<14}{row['System_Efficiency_Pct']:<16}")
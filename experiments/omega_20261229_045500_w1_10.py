import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = [
    "C=CC1=CC=CC=C1", 
    "C(=C)(F)F",     
    "C(C(=O)O)CC(=O)O", 
    "C1=CC=C(C=C1)C(=O)O",
    "FC(F)(F)C(F)(F)C(=O)O" 
]

molecular_data = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    molecular_data.append((smi, mw, logp))

def simulate_degradation_power(mw, logp, efficiency=0.82):
    bond_energy_ev = 3.65 + 0.5 * logp
    current_density_mA = (mw * efficiency * bond_energy_ev) / (const.elementary_charge * 1e18)
    return float(current_density_mA)

G = nx.erdos_renyi_graph(5, 0.5, seed=42)
results = []

for i, (smi, mw, logp) in enumerate(molecular_data):
    current = simulate_degradation_power(mw, logp, efficiency=0.82)
    node_centrality = nx.degree_centrality(G)[i % len(G)]
    effective_flux = current * (1.0 + node_centrality)
    results.append((smi, round(mw, 2), round(logp, 2), round(current, 6), round(effective_flux, 6)))

print("SMILES | MW | LogP | Current (mA) | Flux")
print("-" * 55)
for row in results:
    print(f"{row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]}")
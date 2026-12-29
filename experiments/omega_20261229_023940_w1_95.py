import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

def mol_to_nx(mol):
    G = nx.Graph()
    for atom in mol.GetAtoms():
        G.add_node(atom.GetIdx(), atomic_num=atom.GetAtomicNum())
    for bond in mol.GetBonds():
        G.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond_type=bond.GetBondTypeAsDouble())
    return G

def reaction_kinetics(t, y, k):
    # Simple first-order decay simulation for molecular stability proxy
    return -k * y

smiles_list = [
    "CCO",          # Ethanol
    "C1=CC=CC=C1",  # Benzene
    "CC(=O)OC1=CC=CC=C1C(=O)O", # Aspirin
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", # Caffeine
    "C(C1C(C(C(C(O1)O)O)O)O)O", # Glucose
    "CC1(C(N2C(S1)C(C2=O)NC(=O)CC3=CC=CC=C3)C(=O)O)C" # Penicillin G
]

results = []

for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        
        # Graph analysis
        g = mol_to_nx(mol)
        avg_clustering = nx.average_clustering(g)
        path_length = nx.average_shortest_path_length(g) if nx.is_connected(g) else 0
        
        # ODE Simulation for "Degradation"
        k_rate = 0.1 / (logp + 2.0) if logp > -2 else 0.05
        sol = solve_ivp(reaction_kinetics, [0, 10], [1.0], args=(k_rate,), t_eval=[10])
        final_conc = sol.y[0][-1]
        
        results.append({
            "SMILES": smi[:15] + "..." if len(smi) > 15 else smi,
            "MW": mw,
            "LogP": logp,
            "Cluster": avg_clustering,
            "Stability": final_conc
        })

# Print Table
print(f"{'SMILES':<20} | {'MW':<8} | {'LogP':<8} | {'Cluster':<8} | {'Stability':<8}")
print("-" * 60)
for res in results:
    print(f"{res['SMILES']:<20} | {res['MW']:<8.2f} | {res['LogP']:<8.2f} | {res['Cluster']:<8.3f} | {res['Stability']:<8.3f}")
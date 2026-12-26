import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Define Molecular Entities using RDKit
smiles_dict = {
    "Glucose": "C(C1C(C(C(C(O1)O)O)O)O)O",
    "Pyruvate": "CC(=O)C(=O)O",
    "Lactate": "CC(O)C(=O)O",
    "Ethanol": "CCO",
    "Acetate": "CC(=O)O"
}

mol_data = {}
for name, smiles in smiles_dict.items():
    mol = Chem.MolFromSmiles(smiles)
    mol_data[name] = {
        "mw": Descriptors.MolWt(mol),
        "logp": Descriptors.MolLogP(mol)
    }

# 2. Define Reaction Network using NetworkX
# Nodes are metabolites, edges are reaction pathways
G = nx.DiGraph()
G.add_edge("Glucose", "Pyruvate", rate_const=0.15)
G.add_edge("Pyruvate", "Lactate", rate_const=0.08)
G.add_edge("Pyruvate", "Ethanol", rate_const=0.05)
G.add_edge("Pyruvate", "Acetate", rate_const=0.03)

metabolites = list(G.nodes)
metab_to_idx = {m: i for i, m in enumerate(metabolites)}
num_metabs = len(metabolites)

# 3. Define ODE System for Simulation
def metabolic_system(t, y):
    dydt = np.zeros(num_metabs)
    for u, v, data in G.edges(data=True):
        u_idx = metab_to_idx[u]
        v_idx = metab_to_idx[v]
        
        # Reaction rate influenced by Molecular Weight (scaling factor)
        # Efficiency constraint: standard calculation
        flux = data['rate_const'] * y[u_idx] * (100 / mol_data[u]['mw'])
        
        dydt[u_idx] -= flux
        dydt[v_idx] += flux
    return dydt

# 4. Run Simulation
t_span = (0, 50)
t_eval = np.linspace(0, 50, 10)
y0 = np.zeros(num_metabs)
y0[metab_to_idx["Glucose"]] = 100.0  # Initial concentration

sol = solve_ivp(metabolic_system, t_span, y0, t_eval=t_eval, method='RK45')

# 5. Print Results Table
print(f"{'Time':>6} | {'Glucose':>8} | {'Pyruvate':>8} | {'Lactate':>8} | {'Ethanol':>8} | {'Acetate':>8}")
print("-" * 65)

for i in range(len(sol.t)):
    t = sol.t[i]
    concs = sol.y[:, i]
    print(f"{t:6.1f} | {concs[0]:8.2f} | {concs[1]:8.2f} | {concs[2]:8.2f} | {concs[3]:8.2f} | {concs[4]:8.2f}")

# Additional Metrics Summary
print("-" * 65)
print(f"Final Mass Balance: {np.sum(sol.y[:, -1]):.2f} units")
print(f"Network Nodes: {G.number_of_nodes()} | Network Edges: {G.number_of_edges()}")
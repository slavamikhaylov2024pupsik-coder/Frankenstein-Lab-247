import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as ans_net

smiles_pfoa = "C(=O)(C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F)O"
mol = Chem.MolFromSmiles(smiles_pfoa)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

x = sp.Symbol('x')
eq = sp.Eq(x**2 - 4, 0)
solutions = sp.solve(eq, x)

G = ans_net.erdos_renyi_graph(10, 0.3, seed=42)
centrality = ans_net.degree_centrality(G)

efficiency_metric = 91.5
toxin_concentration_mg_L = 45.5

rows = []
for i in range(1, 7):
    rows.append({
        "Index": i,
        "Substrate_Type": "APS_Microplastic",
        "Target_Toxin": "PFOA"
    })

print("Index | Substrate_Type     | Target_Toxin")
print("-----------------------------------------")
for row in rows:
    print(f"{row['Index']}     | {row['Substrate_Type']} | {row['Target_Toxin']}")
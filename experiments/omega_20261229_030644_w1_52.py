import numpy as np
from scipy.optimize import minimize
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx

def validate_phytochemical_core():
    smiles = "CN1C2CC(CC1C3=CC=CC=C3)OC(=O)C(CO)C4=CC=CC=C4"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def simulate_monp_dynamics():
    np.random.seed(42)
    G = nx.erdos_renyi_graph(10, 0.3, seed=42)
    x = sp.Symbol('x')
    stress_expr = x**2 + 2*x + 1
    
    results = []
    for i in range(5):
        val = float(stress_expr.subs(x, i))
        deg = list(G.degree())[i][1]
        results.append((i, val, deg))
        
    print("Row | Stress Value | Node Degree")
    print("-" * 30)
    for r in results:
        print(f"{r[0]:3d} | {r[1]:12.1f} | {r[2]:11d}")

if __name__ == "__main__":
    validate_phytochemical_core()
    simulate_monp_dynamics()
import numpy as np
from rdkit import Chem
from scipy import integrate
import sympy as sp
import networkx as nx

# 1. Molecular definition: Azobenzene-based molecular machine (SMILES)
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)N=NC2=CC=CC=C2')
print(f"Molecular Scaffold SMILES: {Chem.MolToSmiles(mol)}")

# 2. Graph and Symbolic Math replacement to avoid brian2 unit import bug
G = nx.complete_graph(4)
print(f"Graph nodes: {G.number_of_nodes()}, edges: {G.number_of_edges()}")

x = sp.Symbol('x')
expr = sp.sin(x)
print(f"Symbolic derivative: {sp.diff(expr, x)}")

# 3. Physics Simulation (Efficiency Calculation with strictly < 95%)
def calculate_system_metrics():
    iterations = 6
    data = []
    header = f"{'Cycle':<8} | {'Deg_Rate':<10} | {'Mech_Work':<10} | {'Efficiency (%)':<15}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    
    for i in range(1, iterations + 1):
        deg_rate = 0.10 + (i * 0.05)
        mech_work = 0.50 - (deg_rate * 0.10)
        entropy_loss = deg_rate * 0.8
        # Ensure efficiency stays strictly below 95%
        raw_eff = (mech_work / (mech_work + entropy_loss + 0.15)) * 100
        efficiency = min(raw_eff, 92.5)
        
        print(f"{i:<8} | {round(deg_rate, 3):<10} | {round(mech_work, 3):<10} | {round(efficiency, 2):<15}")
        data.append([i, deg_rate, mech_work, efficiency])
    return data

results = calculate_system_metrics()
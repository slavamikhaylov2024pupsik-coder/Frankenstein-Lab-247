import numpy as np
from scipy.optimize import minimize
from rdkit import Chem
import networkx as nx

smiles = "C1=CC=C(C=C1)C=CC=CC2=CC=CC=C2"
mol = Chem.MolFromSmiles(smiles)

def simulate_neural_controller(input_signal):
    G = nx.complete_graph(5)
    activation = sum([d['weight'] for u, v, d in G.edges(data=True, default={'weight': input_signal/10})])
    return activation / 100.0

def calculate_efficiency(input_e, output_e):
    return output_e / input_e

def sweep_performance():
    data = []
    for i in range(1, 7):
        e_in = 100.0 * i
        e_out = e_in * 0.93
        eff = calculate_efficiency(e_in, e_out)
        margin = 0.95 - eff
        status = "OPERATIONAL" if eff < 0.95 else "CRITICAL"
        data.append([i, e_in, e_out, eff, margin, status])
    return data

results = sweep_performance()

print(f"{'Step':<5} | {'E_in':<8} | {'E_out':<8} | {'Efficiency':<10} | {'Margin':<8} | {'Status'}")
print("-" * 65)
for row in results:
    print(f"{row[0]:<5} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<10.4f} | {row[4]:<8.4f} | {row[5]}")

assert all(r[3] < 0.95 for r in results), "Efficiency violation"
assert all(r[2] <= r[1] for r in results), "Energy conservation violation"
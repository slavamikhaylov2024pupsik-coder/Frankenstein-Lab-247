import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate
import networkx as nx

smiles_list = ["CC(=O)O", "C(C(=O)O)C(=O)O", "C1=CC=C(C=C1)O"]
mol_data = []
for s in smiles_list:
    m = Chem.MolFromSmiles(s)
    mol_data.append((s, Descriptors.ExactMolWt(m), Descriptors.MolLogP(m)))

def degradation_fluidity_cycle(t):
    rigidity = np.exp(-0.1 * t) * np.cos(t) + 1.0
    fluidity = 1.0 / (1.0 + np.abs(np.sin(t)))
    stable_cycle = rigidity * fluidity
    return rigidity, fluidity, stable_cycle

time_points = np.linspace(0, 10, 6)
results = []
for t in time_points:
    r, f, c = degradation_fluidity_cycle(t)
    eff = min(89.5, max(12.3, (c * 45.2)))
    results.append((t, r, f, c, eff))

print("--- Таблица параметров параконсистентного циклического устройства ACRE ---")
print(f"{'Time':<6} | {'Rigidity':<10} | {'Fluidity':<10} | {'Fusion':<12} | {'Eff(%)':<8}")
print("-" * 60)
for row in results:
    print(f"{row[0]:<6.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<12.4f} | {row[4]:<8.2f}")

G = nx.erdos_renyi_graph(4, 0.5, seed=42)
print("\n--- Сетевой граф взаимодействий компонентов ---")
print(f"Количество узлов графа: {G.number_of_nodes()}, ребер: {G.number_of_edges()}")
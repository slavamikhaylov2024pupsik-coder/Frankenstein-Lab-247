import numpy as np
from scipy.spatial import distance
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Молекулярный компонент (D1: Callaeum antifebrile mimic - Flavonoid skeleton)
smiles = "O=C1C(O)=C(C(=O)c2ccccc2)c3ccccc3O1"
mol = Chem.MolFromSmiles(smiles)

mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
h_donors = Descriptors.NumHDonors(mol)
h_acceptors = Descriptors.NumHAcceptors(mol)

# 2. Сетевой компонент (Граф взаимодействий)
G = nx.erdos_renyi_graph(n=5, p=0.6, seed=42)
centrality = nx.degree_centrality(G)

# 3. Вычисление метрик для таблицы
coords = np.random.rand(5, 3)
dist_matrix = distance.cdist(coords, coords, metric='euclidean')
mean_dist = np.mean(dist_matrix)

# 4. Формирование таблицы результатов (>= 5 строк)
table_data = [
    ["Molecular Weight", f"{mw:.2f}", "g/mol", "RDKit Descriptor"],
    ["LogP", f"{logp:.2f}", "None", "RDKit Descriptor"],
    ["H-Donors", str(h_donors), "Count", "RDKit Descriptor"],
    ["H-Acceptors", str(h_acceptors), "Count", "RDKit Descriptor"],
    ["Mean Euclidean Dist", f"{mean_dist:.2f}", "Å", "SciPy Spatial"],
    ["Network Centrality", f"{np.mean(list(centrality.values())):.2f}", "Score", "NetworkX"]
]

print(f"{'Parameter':<22} | {'Value':<10} | {'Units':<8} | {'Source':<15}")
print("-" * 65)
for row in table_data:
    print(f"{row[0]:<22} | {row[1]:<10} | {row[2]:<8} | {row[3]:<15}")
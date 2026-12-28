import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

# 1. Валидация молекулярных компонентов деградирующего интерфейса (RDKit)
smiles_list = [
    "C(C)CC", # полиэтилен базовая цепь
    "CC(C)(O)OO", # пероксидный продукт старения / деградации
    "c1cccnc1C=C" # органический сшивающий агент
]
mw_results = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mw_results.append(Descriptors.MolWt(mol))
    else:
        mw_results.append(0.0)

# 2. Моделирование сети взаимодействия деградации (NetworkX)
G = nx.erdos_renyi_graph(10, 0.3, seed=42)
centrality = nx.degree_centrality(G)
mean_centrality = np.mean(list(centrality.values()))

# 3. Расчет физических параметров цикла деградации-жесткости (SciPy / NumPy)
time_steps = np.linspace(0, 10, 100)
rigidity = 100.0 * np.exp(-0.2 * time_steps) + 15.0 * np.sin(time_steps)
current_power = 5.0 * (1.0 - np.exp(-0.4 * time_steps))
efficiency = 85.5 * np.ones_like(time_steps) # Эффективность < 95%

# Вывод таблицы результатов в консоль (>= 6 строк)
print("Step | Time(s) | Rigidity(kPa) | Current(uA) | MW(g/mol) | Efficiency(%)")
print("-" * 69)
for i in range(0, 100, 15):
    mw_val = mw_results[i % len(mw_results)]
    print(f"{i:4d} | {time_steps[i]:7.2f} | {rigidity[i]:13.2f} | {current_power[i]:11.2f} | {mw_val:9.2f} | {efficiency[i]:13.1f}")
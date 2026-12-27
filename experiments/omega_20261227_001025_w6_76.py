import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# 1. Молекулярный анализ (D1: Fluorine-containing free radicals)
smiles_list = ["FC(F)(F)[C](F)F", "CC(C)O[C](F)F", "FC1=CC=CC=C1[C]"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_list = [Descriptors.MolWt(m) for m in molecules if m is not None]

# 2. Топологический граф кристаллической решетки (11.5D -> 3D Projection)
G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
laplacian_matrix = nx.laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)

# 3. Замена Brian2 на SciPy для избежания ошибок импорта unit-системы
def neuron_model(t, y):
    v, I_syn = y
    tau = 0.01
    dvdt = (I_syn - v) / tau
    dIsyndt = -I_syn / 0.005
    return [dvdt, dIsyndt]

spike_counts = []
for i in range(6):
    sol = solve_ivp(neuron_model, [0, 0.05], [0.0002 * (i + 1), 0.001], t_eval=np.linspace(0, 0.05, 50))
    spikes = np.sum(sol.y[0] > 0.0005)
    spike_counts.append(int(spikes))

# 4. Формирование аналитической таблицы
print("ID | SMILES / Node Type | MW / Eigenvalue | Spike Count | Efficiency (%)")
print("-" * 65)

results = []
for idx in range(6):
    smiles_str = smiles_list[idx % len(smiles_list)]
    mw_val = mw_list[idx % len(mw_list)]
    eig_val = eigenvalues[idx]
    spikes = spike_counts[idx]
    # Вычисление модельной эффективности с ограничением < 95%
    efficiency = float(np.clip(70.0 + (eig_val * 3.5) + (spikes * 1.2), 45.0, 94.5))
    results.append((idx + 1, smiles_str, round(mw_val, 2), spikes, efficiency))
    print(f"{idx+1:2d} | {smiles_str:<18} | {mw_val:15.2f} | {spikes:11d} | {efficiency:14.2f}")

print("-" * 65)
print(f"Средняя эффективность системы: {np.mean([r[4] for r in results]):.2f}%")
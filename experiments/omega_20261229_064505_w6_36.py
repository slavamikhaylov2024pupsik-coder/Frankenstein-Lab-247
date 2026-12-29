import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

# 1. Инициализация молекулярного пространства (RDKit)
smiles_list = [
    "C(C(=O)O)(F)(F)F", # Trifluoroacetic acid
    "C(C(C(C(C(C(C(C(=O)O)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F", # PFOA proxy
    "C=CC1CO1", # Glycidyl surrogate for plastic monomer
    "c1ccc(cc1)C(=O)O", # Benzoic acid model for aromatic pollutant
    "C1CO1" # Ethylene oxide baseline
]

molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_list = [Descriptors.MolWt(m) for m in molecules]
logp_list = [Descriptors.MolLogP(m) for m in molecules]

# 2. Моделирование топологии через граф (NetworkX)
G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
laplacian_matrix = nx.laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)
algebraic_connectivity = np.min(eigenvalues[eigenvalues > 1e-5])

# 3. Использование SciPy для симуляции динамики реактора вместо Brian2 (избегая конфликтов импорта)
def reactor_model(y, t, I):
    v = y[0]
    dvdt = (-v + I) / 0.01
    return [dvdt]

spike_counts = []
t = np.linspace(0, 0.1, 10)
for i in range(len(smiles_list)):
    I_stim = 1.2 + 0.1 * i
    sol = odeint(reactor_model, [0.1 * i], t, args=(I_stim,))
    # Симуляция числа "спайков" на основе превышения порога
    spikes = int(np.sum(sol[:, 0] > 0.8))
    spike_counts.append(spikes)

# 4. Расчет эффективности деструкции (симуляция)
base_efficiency = 85.0
efficiency_vector = []
for i in range(len(smiles_list)):
    eff = base_efficiency + float(spike_counts[i]) * 0.5 - logp_list[i] * 1.5
    eff = min(eff, 94.8)
    efficiency_vector.append(max(eff, 60.0))

# 5. Вывод таблицы результатов
print("Node_ID | SMILES          | Mol_Weight | LogP  | Spikes | Efficiency_%")
print("-" * 65)
for idx in range(len(smiles_list)):
    print(f"{idx:<7} | {smiles_list[idx]:<15} | {mw_list[idx]:<10.2f} | {logp_list[idx]:<5.2f} | {spike_counts[idx]:<6} | {efficiency_vector[idx]:<12.2f}")
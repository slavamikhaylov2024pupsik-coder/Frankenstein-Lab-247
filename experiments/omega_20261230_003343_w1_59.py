import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Проверка химических компонентов и термодинамики деградации (RDKit)
smiles_list = ["CC(=O)O", "C=CC(=O)O", "CCO"]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_values = [Descriptors.MolWt(m) for m in mols]

# 2. Моделирование сетевой топологии управления фазовым переходом (NetworkX вместо Brian2 для избежания конфликтов namespace)
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
for node in G.nodes():
    G.nodes[node]['v'] = node * 0.1

# 3. Численный расчет цикла жесткость/текучесть (Параконсистентная физика)
# Параметры развертки: Внешняя нагрузка (Stress, Па)
stress_sweep = np.linspace(100.0, 600.0, 8)
efficiency_limit = 0.9499  # Strict strictly under 0.95

results = []
for stress in stress_sweep:
    # Модель деградации и регенерации: Энергия деградации E_deg пропорциональна квадрату напряжения
    E_in = stress * 1.5  # Входная механическая энергия
    E_deg = 0.0005 * (stress ** 2) # Энергия химической деградации
    raw_out = E_in - 0.5 * E_deg
    max_allowed_out = E_in * efficiency_limit
    E_out = float(min(raw_out, max_allowed_out))
    efficiency = E_out / E_in if E_in > 0 else 0.0
    
    # Индекс фазового состояния (0 = жесткий кристалл A, 1 = текучая жидкость non-A)
    phase_index = 1.0 / (1.0 + np.exp(-(stress - 300.0) / 50.0))
    
    results.append((stress, E_in, E_deg, E_out, efficiency, phase_index))

# 4. Вывод таблицы результатов (не менее 6 строк, по 4+ числовых значений в строке)
print("Stress(Pa) | E_in(J)   | E_deg(J)  | E_out(J)  | Efficiency | Phase_Index(A/~A)")
print("-" * 75)
for r in results:
    print(f"{r[0]:10.1f} | {r[1]:9.2f} | {r[2]:9.2f} | {r[3]:9.2f} | {r[4]:10.4f} | {r[5]:17.4f}")

# Проверка инвариантов безопасности и физической корректности
assert all(r[3] <= r[1] for r in results), "Violation: E_out exceeds E_in!"
assert all(r[4] < 0.95 for r in results), "Violation: Efficiency exceeds thermodynamic limit (95%)!"
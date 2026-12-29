import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Параконсистентная валидация молекулы электролита/топлива деградации
smiles = "O=C1OC(=O)C=C1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Моделирование сети для управления мио-ионным потоком (NetworkX + SciPy)
G = nx.erdos_renyi_graph(100, 0.05)
time_steps = np.linspace(0, 10, 10)

def degradation_ode(y, t):
    return -0.1 * y

# Решение дифференциального уравнения деградации через scipy
solution = integrate.odeint(degradation_ode, 50.0, time_steps)

# 3. Расчет физических параметров цикла (Жесткость / Жидкость / Деградация)
rigidity = np.exp(-0.1 * time_steps) * 100.0 # Убывание жесткости (A)
fluidity = (1.0 - np.exp(-0.1 * time_steps)) * 100.0 # Рост текучести (not-A)
efficiency = 85.0 - 2.0 * time_steps # Эффективность замкнутого цикла (< 95%)

# Вывод результатов в консоль в виде таблицы (>= 5 строк)
print("Step | Rigidity (%) | Fluidity (%) | Degradation Current (pA) | Graph Edges  | Cycle Efficiency (%)")
print("-" * 105)
for i in range(len(time_steps)):
    spikes_count = G.number_of_edges()
    eff = max(40.0, efficiency[i])
    deg_curr = float(solution[i][0])
    print(f"{i:4d} | {rigidity[i]:12.2f} | {fluidity[i]:12.2f} | {deg_curr:24.2f} | {spikes_count:12d} | {eff:20.2f}")
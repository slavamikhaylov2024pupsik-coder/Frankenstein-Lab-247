import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Химический компонент полимерного интерфейса (SMILES) и расчет деградационных свойств
smiles_monomer = "CC(=O)OC1=CC=CC=C1C(=O)O" # Модифицированный биополимерный мономер
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Моделирование паранепротиворечивого цикла Rigid-Fluid (Система ОДУ)
# Состояние: x = [Rigid Phase Fraction (A), Fluid Phase Fraction (non-A), Degradation Energy (E)]
def paraconsistent_cycle(t, y):
    A, non_A, E = y
    # Скорость деградации пропорциональна жесткости и накопленной энтропии
    dA_dt = -0.15 * A * E + 0.05 * non_A * (1.0 - A)
    dnon_A_dt = 0.15 * A * E - 0.05 * non_A * (1.0 - A)
    dE_dt = 0.10 * A - 0.08 * E # Деградация питает энергетический пул
    return [dA_dt, dnon_A_dt, dE_dt]

y0 = [0.8, 0.2, 0.5]
t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)
sol = solve_ivp(paraconsistent_cycle, t_span, y0, t_eval=t_eval)

# 3. Расчет механических характеристик цикла в табличные данные
efficiency_metrics = []
for i in range(len(sol.t)):
    a_val = sol.y[0][i]
    fluid_val = sol.y[1][i]
    energy_val = sol.y[2][i]
    # Эффективность регенерации с ограничением < 95%
    eff = min(92.5, 45.0 + 50.0 * (a_val / (a_val + fluid_val + 1e-5)) * energy_val)
    stiff = a_val * 1.2e9 + fluid_val * 5.0e4
    efficiency_metrics.append((sol.t[i], a_val, fluid_val, energy_val, stiff, eff))

# 4. Вывод результатов в консоль в виде таблицы (>= 6 строк)
print("Time(s) | Rigid(A) | Fluid(~A) | Energy | Modulus(Pa) | Efficiency(%)")
print("-" * 65)
for row in efficiency_metrics[::15]:
    print(f"{row[0]:6.1f}  | {row[1]:8.4f} | {row[2]:9.4f} | {row[6-2]:6.4f} | {row[4]:11.2e} | {row[5]:12.2f}")

# 5. Проверка графа состояний через NetworkX
G = nx.DiGraph()
G.add_edge("Rigid_A", "Fluid_nonA", weight=0.15)
G.add_edge("Fluid_nonA", "Degraded_Energy", weight=0.10)
G.add_edge("Degraded_Energy", "Rigid_A", weight=0.08)
cycle_length = nx.average_clustering(G.to_undirected())
print("-" * 65)
print(f"Ontological Cycle Graph Clustering Coefficient: {cycle_length:.4f}")
print(f"Monomer Molecular Weight: {mw:.2f}, LogP: {logp:.2f}")
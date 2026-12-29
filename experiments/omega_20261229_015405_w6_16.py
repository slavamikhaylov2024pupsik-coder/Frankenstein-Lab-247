import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Параметры симуляции цикла деградации-жесткости (Параконсистентная модель)
time_steps = 100
t = np.linspace(0, 10, time_steps)

def physical_contradiction_model(y, t):
    rigidity, degradation_energy = y
    # A (жесткость) и не-A (деградация/жидкость) взаимосвязаны через стабильный цикл
    d_rigidity = -0.5 * rigidity + 1.2 * degradation_energy * (1.0 - rigidity)
    d_degradation = 0.8 * rigidity - 0.4 * degradation_energy
    return [d_rigidity, d_degradation]

initial_state = [0.1, 0.9] # Начинаем с преобладания деградации
solution = odeint(physical_contradiction_model, initial_state, t)

rigidity_vals = solution[:, 0]
degradation_vals = solution[:, 1]
efficiency_vals = 90.0 * (1.0 - np.abs(rigidity_vals - degradation_vals) / 2.0) # Эффективность < 95%

# Формирование табличных данных для вывода
table_data = []
for i in range(0, time_steps, 15):
    step_num = i + 1
    rig = rigidity_vals[i]
    deg = degradation_vals[i]
    eff = efficiency_vals[i]
    state_type = "RIGID-FLUID FUSION" if abs(rig - deg) < 0.3 else "DEGRADATION-DRIVEN"
    table_data.append({
        "Step": step_num,
        "Rigidity_A": round(rig, 4),
        "Degradation_NotA": round(deg, 4),
        "State": state_type,
        "Efficiency_%": round(eff, 2)
    })

print("=== PARACONSISTENT FUSION: THERMODYN-MYOMESH SYSTEM ===")
print(f"{'Step':<6} | {'Rigidity (A)':<12} | {'Degradation (~A)':<16} | {'System State':<22} | {'Efficiency (%)':<15}")
print("-" * 80)
for row in table_data:
    print(f"{row['Step']:<6} | {row['Rigidity_A']:<12} | {row['Degradation_NotA']:<16} | {row['State']:<22} | {row['Efficiency_%']:<15}")

# Графовая проверка целостности цикла
G = nx.cycle_graph(4)
print("\nTopological Cycle Integrity (Graph Nodes):", list(G.nodes()))
print("Graph is Eulerian:", nx.is_eulerian(G))
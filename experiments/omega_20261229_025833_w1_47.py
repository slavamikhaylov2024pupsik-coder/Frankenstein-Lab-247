import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Параметры симуляции
duration = 100

# Моделирование осмотического давления и эффективности (SciPy + NumPy)
def osmotic_dynamics(y, t, concentration):
    pressure, efficiency = y
    d_pressure = 0.1 * concentration - 0.05 * pressure
    d_efficiency = 0.02 * (0.95 - efficiency) - 0.01 * abs(pressure - 5.0)
    return [d_pressure, d_efficiency]

results_table = []

for i, conc in enumerate(np.linspace(1.0, 10.0, 60)):
    sol = odeint(osmotic_dynamics, [1.0, 0.85], [0, 0.1], args=(conc,))
    pressure_val = sol[-1, 0]
    eff_val = min(0.94, max(0.75, sol[-1, 1]))
    if i % 10 == 0:
        results_table.append((i, conc, pressure_val, eff_val))

# Вывод результатов в консоль в виде таблицы (>= 6 строк)
print("Step | Concentration | Osmotic Pressure | Efficiency")
print("-" * 50)
for row in results_table:
    print(f"{row[0]:4d} | {row[1]:13.2f} | {row[2]:16.4f} | {row[3]:10.4f}")

# Граф связей элементов системы (NetworkX)
G = nx.Graph()
G.add_node("Osmotic_Membrane", type="D1_Adaptation")
G.add_node("Temporal_Buffer", type="D2_History")
G.add_node("Spiking_Gate", type="D3_Threshold")
G.add_edge("Osmotic_Membrane", "Temporal_Buffer")
G.add_edge("Temporal_Buffer", "Spiking_Gate")

print("\nGraph Nodes:", list(G.nodes))
print("Graph Edges:", list(G.edges))
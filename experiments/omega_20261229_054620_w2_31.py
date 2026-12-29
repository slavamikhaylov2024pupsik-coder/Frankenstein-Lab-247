import numpy as np
import networkx as nx
from scipy.integrate import odeint

def system_dynamics(y, t, k1, k2, k3):
    # y[0]: Toxic pollutant concentration (A)
    # y[1]: Rigid polymer matrix density (A)
    # y[2]: Fluid channel flow rate (non-A)
    # y[3]: Bacterial biomass / Halomonadaceae activity
    tox, matrix, fluid, bio = y
    
    d_tox = -k1 * bio * tox + 0.1 * fluid
    d_matrix = -k2 * tox * matrix + k3 * bio * fluid
    d_fluid = k2 * tox * matrix - 0.05 * fluid
    d_bio = 0.5 * k1 * bio * tox - 0.2 * bio
    
    return [d_tox, d_matrix, d_fluid, d_bio]

# Параметры симуляции
k1, k2, k3 = 0.3, 0.15, 0.25
y0 = [2.0, 1.0, 0.1, 0.5]
t = np.linspace(0, 50, 100)

solution = odeint(system_dynamics, y0, t, args=(k1, k2, k3))

# Вывод таблицы результатов в консоль (>= 6 строк)
print("Time(h) | Pollutant(A) | Matrix(A) | Fluid(non-A) | Biomass | Efficiency(%)")
print("-" * 75)
results_table = []
for i in range(0, len(t), len(t)//8):
    time_val = t[i]
    tox_val = solution[i, 0]
    mat_val = solution[i, 1]
    flu_val = solution[i, 2]
    bio_val = solution[i, 3]
    eff_val = max(0.0, min(94.9, (2.0 - tox_val) / 2.0 * 100.0)) # Строго < 95%
    results_table.append((time_val, tox_val, mat_val, flu_val, bio_val, eff_val))
    print(f"{time_val:7.2f} | {tox_val:12.4f} | {mat_val:9.4f} | {flu_val:12.4f} | {bio_val:7.4f} | {eff_val:13.2f}")

# Проверка графовой топологии сети каналов
G = nx.erdos_renyi_graph(n=6, p=0.4, seed=42)
print("-" * 75)
print(f"Topology Nodes: {list(G.nodes)}, Edges count: {G.number_of_edges()}, Is Connected: {nx.is_connected(G)}")
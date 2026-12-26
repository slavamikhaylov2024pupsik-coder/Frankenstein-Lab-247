import numpy as np
import networkx as nx
from scipy.stats import norm

# Параметры механо-химического цикла
cycles = 10
efficiency_factor = 0.88  # < 95%
data = []

# Симуляция физической деградации с использованием графа для связей
G = nx.erdos_renyi_graph(n=20, p=0.1)
nodes_count = G.number_of_nodes()

for i in range(cycles):
    # Использование scipy для генерации случайных величин
    deg_energy = norm.rvs(loc=0.25, scale=0.05)
    res_energy = deg_energy * efficiency_factor
    net_gain = res_energy - deg_energy
    
    data.append({
        "Cycle": i + 1,
        "Deg_E": round(deg_energy, 4),
        "Res_E": round(res_energy, 4),
        "Eff_Pct": round(efficiency_factor * 100, 2),
        "Stability": round(1 - abs(net_gain), 4),
        "Status": "Stable" if net_gain < 0 else "Unstable"
    })

# Вывод таблицы
header = f"{'Cycle':<8} | {'Deg_E':<8} | {'Res_E':<8} | {'Eff_Pct':<8} | {'Stability':<10} | {'Status':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row['Cycle']:<8} | {row['Deg_E']:<8} | {row['Res_E']:<8} | {row['Eff_Pct']:<8} | {row['Stability']:<10} | {row['Status']:<10}")

# Использование networkx для анализа топологии
print(f"\nNetwork Topology Nodes: {nodes_count}")
print(f"Average Clustering: {round(nx.average_clustering(G), 4)}")
import numpy as np
import networkx as nx
from scipy.stats import linregress

# Параметры поляронного цикла
cycles = np.linspace(10, 60, 6)
efficiency = [0.92, 0.91, 0.89, 0.87, 0.85, 0.83]
stress = [1.2, 1.5, 1.9, 2.4, 3.1, 4.0]
phase_state = ['Rigid', 'Rigid', 'Transition', 'Fluid', 'Fluid', 'Recovery']
density = [1e18, 1.2e18, 1.5e18, 1.8e18, 2.1e18, 2.5e18]
loss = [0.08, 0.09, 0.11, 0.13, 0.15, 0.17]

# Вывод таблицы
header = f"{'Cycle':<8} | {'Density':<12} | {'Eff':<6} | {'Stress':<6} | {'Phase':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{int(cycles[i]):<8} | {density[i]:<12.1e} | {efficiency[i]:<6.2f} | {stress[i]:<6.1f} | {phase_state[i]:<10}")

# Анализ графа взаимодействий
G = nx.cycle_graph(6)
nx.set_node_attributes(G, {i: {'phase': phase_state[i]} for i in range(6)})
centrality = nx.degree_centrality(G)

def validate_physics(eff_list):
    return all(e < 0.95 for e in eff_list)

slope, intercept, _, _, _ = linregress(cycles, efficiency)

print(f"\nPhysics Validation: {validate_physics(efficiency)}")
print(f"Efficiency Trend Slope: {slope:.5f}")
print(f"Network Centrality: {list(centrality.values())[0]:.2f}")
print(f"System Stability: {'Stable' if slope < 0 else 'Unstable'}")
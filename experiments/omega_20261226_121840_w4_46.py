import numpy as np
import scipy.optimize as opt
import networkx as nx

def calculate_system_efficiency(neural_drift, friction_loss):
    base_efficiency = 0.94
    loss = (neural_drift * 0.15) + (friction_loss * 0.05)
    return max(0.0, base_efficiency - loss)

data = []
header = ["Cycle", "Drift", "Friction", "Ratio", "Efficiency_Perc"]
for i in range(1, 7):
    drift = 0.05 * i
    friction = 0.02 * i
    eff = calculate_system_efficiency(drift, friction)
    data.append([i, round(drift, 2), round(friction, 2), round(eff, 4), round(eff * 100, 2)])

print(f"{header[0]:<8} {header[1]:<8} {header[2]:<10} {header[3]:<8} {header[4]:<15}")
for row in data:
    print(f"{row[0]:<8} {row[1]:<8} {row[2]:<10} {row[3]:<8} {row[4]:<15}")

G = nx.erdos_renyi_graph(n=10, p=0.3, seed=42)
print(f"\nNeural-Gel Interface Topology: {G.number_of_nodes()} nodes, {G.number_of_edges()} connections")

def objective(x):
    return (calculate_system_efficiency(x[0], x[1]) - 0.90)**2

res = opt.minimize(objective, [0.1, 0.1], bounds=[(0, 1), (0, 1)])
print(f"Optimal Transduction Parameters: Drift={res.x[0]:.3f}, Friction={res.x[1]:.3f}")
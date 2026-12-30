import numpy as np
import scipy.integrate as integrate
import networkx as nx

EFFICIENCY_LIMIT = 0.95
BASE_INPUT_ENERGY = 100.0
STATUS_MAP = {True: "Operational", False: "Warning"}

def simulate_energy_dynamics(iterations=6):
    data = []
    for i in range(1, iterations + 1):
        efficiency = 0.90 + (0.01 * np.sin(i))
        loss_factor = 0.05 * np.exp(-0.1 * i)
        
        e_in = BASE_INPUT_ENERGY
        e_out = e_in * efficiency * (1 - loss_factor)
        
        is_safe = e_out <= (e_in * EFFICIENCY_LIMIT)
        
        data.append([i, round(e_in, 2), round(e_out, 2), round(efficiency, 3), STATUS_MAP[is_safe]])
    
    return data

results = simulate_energy_dynamics(6)

header = f"{'Iter':<6} | {'E_In':<8} | {'E_Out':<8} | {'Eff':<8} | {'Status':<12}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<6} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8} | {row[4]:<12}")

for row in results:
    assert row[2] <= (BASE_INPUT_ENERGY * EFFICIENCY_LIMIT), "Energy conservation violation"
    assert row[3] < EFFICIENCY_LIMIT, "Efficiency constraint violation"

G = nx.Graph()
G.add_edges_from([(1, 2), (2, 3), (3, 4)])
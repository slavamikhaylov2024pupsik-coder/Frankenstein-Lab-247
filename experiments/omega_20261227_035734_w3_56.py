import numpy as np
import scipy.integrate as integrate
import networkx as nx

np.random.seed(42)
num_nodes = 50
time_steps = 6

G = nx.erdos_renyi_graph(n=num_nodes, p=0.15, seed=42)
adjacency_matrix = nx.adjacency_matrix(G).toarray()

time_axis = np.linspace(0.0, 50.0, time_steps)
efficiency_data = []

for i, t_val in enumerate(time_axis):
    V = np.random.uniform(0.1, 0.9, num_nodes) + 0.1 * np.sin(t_val / 5.0)
    d_deg = np.clip(0.2 + 0.05 * np.cos(t_val / 10.0) + np.mean(V) * 0.1, 0.0, 1.0)
    
    eff = float(np.clip(85.0 - d_deg * 25.0 + np.sin(t_val * 0.1) * 3.5, 45.0, 94.9))
    dissipation = float(100.0 - eff)
    flux_quanta = int(363168 * (1.0 - d_deg * 0.1))
    
    efficiency_data.append({
        "Time (ms)": float(t_val),
        "Rigidity (A)": float(1.0 - d_deg),
        "Fluidity (~A)": float(d_deg),
        "Active Flux Quanta": flux_quanta,
        "Cycle Efficiency (%)": round(eff, 2),
        "Dissipation Loss (%)": round(dissipation, 2)
    })

print("=== PARACONSISTENT CRYOGENIC PROCESSOR METRICS (CAFP-1) ===")
header = f"{'Time (ms)':<12} | {'Rigidity (A)':<14} | {'Fluidity (~A)':<15} | {'Flux Quanta':<14} | {'Efficiency (%)':<16} | {'Dissipation (%)':<16}"
print(header)
print("-" * len(header))

for row in efficiency_data:
    print(f"{row['Time (ms)']:<12.1f} | "
          f"{row['Rigidity (A)']:<14.4f} | "
          f"{row['Fluidity (~A)']:<15.4f} | "
          f"{row['Active Flux Quanta']:<14d} | "
          f"{row['Cycle Efficiency (%)']:<16.2f} | "
          f"{row['Dissipation Loss (%)']:<16.2f}")
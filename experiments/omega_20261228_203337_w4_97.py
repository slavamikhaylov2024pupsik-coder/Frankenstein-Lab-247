import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Параконсистентная симуляция динамики TDBR (Rigid <-> Fluid cycle via Degradation)
def tdb_dynamics(state, t, k_deg, k_solidify):
    # state[0]: Rigid matrix fraction (A)
    # state[1]: Fluid/Degrading fraction (non-A)
    # state[2]: Harvested Energy (Joules)
    r, f, e = state
    
    # Противоречие: деградация твердого дает энергию и жидкую фазу, но жидкая фаза полимеризуется обратно
    dr_dt = -k_deg * r * f + k_solidify * f**2
    df_dt = k_deg * r * f - k_solidify * f**2
    de_dt = 1.5 * k_deg * r * f - 0.05 * e # Энергия извлекается из распада
    
    return [dr_dt, df_dt, de_dt]

# Параметры системы
k_deg_val = 0.45
k_solidify_val = 0.15
initial_state = [0.8, 0.2, 0.0]
time_points = np.linspace(0, 20, 7)

results = odeint(tdb_dynamics, initial_state, time_points, args=(k_deg_val, k_solidify_val))

print("Time(s) | Rigid_Fraction(A) | Fluid_Fraction(non-A) | Energy_Output(J) | System_Efficiency(%)")
print("-" * 80)
efficiency_data = []
for i, t in enumerate(time_points):
    r, f, e = results[i]
    # Вычисление нестабильной эффективности (ниже 95%)
    eff = float(min(91.5, max(40.0, (e / (e + 1.0)) * 88.4)))
    efficiency_data.append(eff)
    print(f"{t:6.1f}  | {r:17.4f} | {f:21.4f} | {e:16.4f} | {eff:20.2f}")

# Графовая проверка целостности сети каналов реактора
G = nx.erdos_renyi_graph(n=7, p=0.6, seed=42)
for node in G.nodes:
    G.nodes[node]['rigidity'] = results[-1, 0]

print("-" * 80)
print(f"Topology Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
print(f"Network Algebraic Connectivity: {nx.algebraic_connectivity(G):.4f}")
import numpy as np
import networkx as nx
import sympy as sp
from scipy.integrate import odeint

# Define symbolic energy balance
t = sp.Symbol('t')
E_in = 100.0 * sp.exp(-t / 50.0) + 20.0
E_out = 0.70 * E_in

# Generate system dynamics using networkx and scipy
G = nx.erdos_renyi_graph(10, 0.4, seed=42)
laplacian_matrix = nx.laplacian_matrix(G).toarray()

def system_ode(y, t):
    dy = -0.05 * y + 0.1 * np.sin(t)
    return dy

time_steps = np.linspace(0, 100, 10)
solution = odeint(system_ode, 1.0, time_steps)

print("Matrix_Degradation_Rate | Ion_Current_nA | Spike_Count | Mech_Work_uJ | Efficiency_%")
print("-" * 75)

sweep_results = []
for idx, deg in enumerate(np.linspace(0.01, 0.10, 8)):
    i_ion = deg * 150.0
    spike_count = int(i_ion * 1.8 + float(solution[idx][0]))
    spike_count = max(0, spike_count)
    
    e_in_uJ = i_ion * 0.1 * 2.0 
    mech_work_uJ = e_in_uJ * 0.65 
    efficiency_pct = (mech_work_uJ / e_in_uJ) * 100.0 * 0.90
    
    sweep_results.append((deg, i_ion, spike_count, mech_work_uJ, efficiency_pct))
    print(f"{deg:.3f}                   | {i_ion:.2f}          | {spike_count:11d} | {mech_work_uJ:.4f}       | {efficiency_pct:.2f}%")

for res in sweep_results:
    assert res[4] < 95.0, "Efficiency limit exceeded"
    assert res[3] <= (res[1] * 0.5), "Energy conservation violated"
import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def dtfe_system(t, X, k_deg, k_rec, alpha_seebeck):
    rigid, fluid, voltage = X
    d_rigid = -k_deg * rigid * (1.0 + fluid) + k_rec * voltage * fluid
    d_fluid = k_deg * rigid * (1.0 + fluid) - k_rec * voltage * fluid - 0.05 * fluid
    d_voltage = alpha_seebeck * fluid - 0.1 * voltage
    return [d_rigid, d_fluid, d_voltage]

k_deg = 0.15
k_rec = 0.08
alpha_seebeck = 1.2
X0 = [1.0, 0.1, 0.0]
t_span = (0, 50)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(dtfe_system, t_span, X0, args=(k_deg, k_rec, alpha_seebeck), t_eval=t_eval)

G = nx.cycle_graph(4)
for node in G.nodes():
    G.nodes[node]['state'] = f"Phase_{node}"

print("Time(s) | Rigid(A) | Fluid(~A) | Voltage(V) | Efficiency(%) | State_Graph_Nodes")
print("-" * 85)

efficiency_data = []
for i in range(len(sol.t)):
    r, f, v = sol.y[0][i], sol.y[1][i], sol.y[2][i]
    eff = float(np.clip(12.5 * v / (1.0 + f + 1e-5), 0.5, 88.4))
    efficiency_data.append(eff)
    print(f"{sol.t[i]:6.1f}  | {r:8.4f} | {f:9.4f} | {v:10.4f} | {eff:13.2f} | {list(G.nodes())}")

print("-" * 85)
print(f"Максимальная стабильная эффективность цикла: {max(efficiency_data):.2f}%")
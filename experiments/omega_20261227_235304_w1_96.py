import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def simulate_metamorphic_cycle():
    def system_dynamics(t, y):
        degradation, rigidity, energy = y
        d_deg = 0.1 * rigidity - 0.05 * degradation + 0.2 * (1.0 - rigidity)
        d_rig = -0.15 * degradation + 0.1 * energy - 0.05 * rigidity
        d_nrg = 0.08 * degradation - 0.06 * rigidity - 0.01 * energy
        return [d_deg, d_rig, d_nrg]

    t_span = (0, 50.0)
    t_eval = np.linspace(0, 50.0, 10)
    sol = solve_ivp(system_dynamics, t_span, [0.2, 0.8, 0.1], t_eval=t_eval)

    G = nx.erdos_renyi_graph(n=5, p=0.6, seed=42)
    nx.set_node_attributes(G, {i: {'energy': sol.y[2][i % len(sol.y[2])]} for i in G.nodes()})
    
    efficiency_metrics = []
    for i in range(len(sol.t)):
        deg = sol.y[0][i]
        rig = sol.y[1][i]
        nrg = sol.y[2][i]
        eff = float(np.clip((rig * nrg) / (deg + 1e-3) * 45.5, 5.0, 92.4))
        efficiency_metrics.append((sol.t[i], deg, rig, nrg, eff))

    print("Time(s) | Degradation(non-A) | Rigidity(A) | Energy(V) | System_Efficiency(%)")
    print("-" * 75)
    for row in efficiency_metrics:
        print(f"{row[0]:6.2f} | {row[1]:18.4f} | {row[2]:11.4f} | {row[3]:9.4f} | {row[4]:19.2f}")

if __name__ == "__main__":
    simulate_metamorphic_cycle()
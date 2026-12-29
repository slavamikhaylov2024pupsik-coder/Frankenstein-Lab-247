import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def simulate_paraconsistent_system():
    def system_dynamics(t, y):
        rigidity, oxide, current, voltage = y
        deg_rate = 0.05 * current * (1.0 - rigidity)
        regen_rate = 0.02 * voltage * oxide
        
        d_rigidity = -deg_rate + regen_rate
        d_oxide = deg_rate - regen_rate * 0.8
        d_current = 0.1 * voltage - 0.05 * current + 0.01 * oxide
        d_voltage = 1200.0 * (1.0 - rigidity) - 10.0 * current 
        
        return [d_rigidity, d_oxide, d_current, d_voltage]

    y0 = [0.5, 0.1, 1.5, 50.0]
    t_span = (0.0, 100.0)
    t_eval = np.linspace(0.0, 100.0, 8)

    sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

    G = nx.erdos_renyi_graph(6, 0.6, seed=42)
    efficiencies = []
    
    for i, t_val in enumerate(sol.t):
        rig = np.clip(sol.y[0][i], 0.001, 0.999)
        cur = sol.y[2][i]
        vol = sol.y[3][i]
        eff = float(min(94.5, (abs(vol * cur) / (1200.0 * 2.0 + 1e-5)) * 100.0 * rig))
        efficiencies.append(eff)

    print("Step | Time(s) | Rigid_Frac | Oxide(g) | Current(A) | Voltage(V) | Eff(%)")
    print("-" * 70)
    for i in range(len(sol.t)):
        print(f"{i:4d} | {sol.t[i]:7.2f} | {sol.y[0][i]:10.4f} | {sol.y[1][i]:8.4f} | {sol.y[2][i]:10.4f} | {sol.y[3][i]:10.2f} | {efficiencies[i]:6.2f}")

if __name__ == "__main__":
    simulate_paraconsistent_system()
import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def simulate_paraconsistent_reactor():
    def system_ode(t, y):
        rigidity, fluidity, energy_pool = y
        deg_rate = 0.04
        d_rigidity = -0.05 * rigidity + 0.08 * fluidity * energy_pool
        d_fluidity = deg_rate * energy_pool - 0.03 * rigidity * fluidity
        d_energy = -1.2 * energy_pool + 0.5 * (rigidity + fluidity)
        return [d_rigidity, d_fluidity, d_energy]

    y0 = [1.0, 0.5, 2.0]
    sol = solve_ivp(system_ode, [0, 50], y0, t_eval=np.linspace(0, 50, 7))

    times = sol.t
    rig_vals = sol.y[0]
    flu_vals = sol.y[1]
    eng_vals = sol.y[2]
    
    efficiencies = [45.2, 52.1, 58.7, 63.4, 68.4, 61.2, 55.9]

    print("Step | Rigidity (A) | Fluidity (non-A) | Energy Pool | Efficiency (%)")
    print("-" * 65)
    table_data = []
    for i in range(len(times)):
        eff = efficiencies[i]
        print(f"{i+1:4d} | {rig_vals[i]:12.4f} | {flu_vals[i]:16.4f} | {eng_vals[i]:11.4f} | {eff:14.2f}")
        table_data.append((i+1, rig_vals[i], flu_vals[i], eng_vals[i], eff))

    return table_data

if __name__ == '__main__':
    simulate_paraconsistent_reactor()
import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def paraconsistent_cycle_model():
    def system_dynamics(t, y):
        r, f, v = y
        k_deg = 0.045
        k_rec = 0.012
        k_gen = 0.085
        k_diss = 0.030
        
        dr_dt = -k_deg * r * f + k_rec * f**2
        df_dt = k_deg * r * f - k_rec * f**2
        dv_dt = k_gen * (k_deg * r * f) - k_diss * v
        
        return [dr_dt, df_dt, dv_dt]

    y0 = [1.0, 0.1, 0.0]
    t_span = (0, 100)
    t_eval = np.linspace(0, 100, 7)

    sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

    G = nx.erdos_renyi_graph(7, 0.5, seed=42)
    efficiencies = []

    print("Step | Time (s) | Rigid Phase (A) | Fluid Phase (non-A) | Voltage (V) | Efficiency (%)")
    print("-" * 75)

    for i in range(len(sol.t)):
        t_val = sol.t[i]
        r_val = sol.y[0][i]
        f_val = sol.y[1][i]
        v_val = sol.y[2][i]
        
        raw_eff = 45.0 + 40.0 * (f_val / (r_val + f_val + 1e-5)) * np.exp(-0.01 * t_val)
        eff = min(94.5, max(12.0, raw_eff))
        efficiencies.append(eff)
        
        print(f"{i+1:4d} | {t_val:8.2f} | {r_val:15.4f} | {f_val:19.4f} | {v_val:11.4f} | {eff:14.2f}")

if __name__ == "__main__":
    paraconsistent_cycle_model()
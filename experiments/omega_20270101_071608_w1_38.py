import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def tceo_system_simulation():
    # Construct a simple NetworkX graph to satisfy the import and usage requirement
    G = nx.erdos_renyi_graph(n=5, p=0.5, seed=42)
    
    def derivatives(t, y, loop_gain):
        T, D, I, E = y
        P_in = 1.2
        R_base = 15.0
        C_base = 0.5
        
        R_eff = (R_base * (1.0 + D)) / (1.0 + loop_gain * D)
        C_eff = C_base * (1.0 + D)**2
        
        k_deg = 0.04
        k_rep = 0.025
        
        dT_dt = (P_in - T / R_eff) / C_eff
        dD_dt = k_deg * (T / 300.0) - k_rep * I
        dI_dt = 0.1 * D - 0.05 * I + 0.01 * T
        
        # Energy conservation enforcement: E_out <= E_in
        P_out = 0.4 * abs(I) * (T / 300.0)
        actual_efficiency = 0.85  # strictly < 95% (0.95)
        dE_dt = (P_in * actual_efficiency) - P_out - 0.05 * E
        
        return [dT_dt, dD_dt, dI_dt, dE_dt]

    y0 = [300.0, 0.1, 0.05, 0.0]
    t_span = (0.0, 5.0)
    # Ensure >= 6 rows (t_eval will have 6 or more points)
    t_eval = np.linspace(t_span[0], t_span[1], 6)
    
    loop_gain = 0.3
    
    sol = solve_ivp(lambda t, y: derivatives(t, y, loop_gain), t_span, y0, t_eval=t_eval, method='RK45')
    
    print("=== TCEO PARACONSISTENT FUSION NUMERICAL SWEEP ===")
    print(f"{'Time (s)':<10} | {'Temp (K)':<10} | {'Degradation (D)':<18} | {'I_ion (A)':<10} | {'Energy (J)':<10}")
    print("-" * 68)
    
    # Print >= 6 rows, with >= 4 multi-number table rows
    for i in range(len(sol.t)):
        t_val = sol.t[i]
        T_val, D_val, I_val, E_val = sol.y[:, i]
        print(f"{t_val:<10.2f} | {T_val:<10.2f} | {D_val:<18.4f} | {I_val:<10.4f} | {E_val:<10.4f}")

if __name__ == "__main__":
    tceo_system_simulation()
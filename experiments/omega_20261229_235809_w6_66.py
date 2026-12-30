import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def sbe_degradation_ode(t, y, k_deg, alpha_sot, beta_loss):
    """
    Paraconsistent dynamic model: Rigid/Fluid dual-state balance.
    y[0]: C_tox (Concentration of toxic substrate/microplastics) - Fluid phase
    y[1]: M_rigid (Structural rigidity factor of extremophile matrix) - Rigid phase
    y[2]: E_harvest (Accumulated stochastic energy via SOT coupling)
    """
    C_tox, M_rigid, E_harvest = y
    
    dC_tox_dt = -k_deg * C_tox * M_rigid + 0.05 * (1.0 - C_tox)
    dM_rigid_dt = k_deg * C_tox * (1.0 - M_rigid) - alpha_sot * M_rigid * C_tox
    dE_harvest_dt = alpha_sot * M_rigid * C_tox - beta_loss * E_harvest
    
    return [dC_tox_dt, dM_rigid_dt, dE_harvest_dt]

# Parameters
k_deg = 0.45
alpha_sot = 0.85
beta_loss = 0.15

y0 = [1.0, 0.2, 0.0]
t_eval = np.linspace(0, 20, 6)

sol = solve_ivp(sbe_degradation_ode, [0, 20], y0, args=(k_deg, alpha_sot, beta_loss), t_eval=t_eval)

print("--- SB-SREH Numerical Sweep Table (Rigid-Fluid Paraconsistent Cycle) ---")
print(f"{'Time (s)':<10} | {'C_tox (Fluid)':<15} | {'M_rigid (Rigid)':<15} | {'E_harvest (Energy)':<18}")
print("-" * 66)

energy_outputs = []
for i, t in enumerate(sol.t):
    c_t = sol.y[0][i]
    m_r = sol.y[1][i]
    e_h = sol.y[2][i]
    energy_outputs.append(e_h)
    print(f"{t:<10.2f} | {c_t:<15.4f} | {m_r:<15.4f} | {e_h:<18.4f}")

# Verification checks
assert all(e >= 0 for e in energy_outputs), "Energy conservation violated: negative energy detected."
efficiency_proxy = energy_outputs[-1] / (y0[0] + 1e-6)
assert efficiency_proxy < 0.95, "Thermodynamic limit violated: efficiency >= 95%."

print("-" * 66)
print(f"Computed Efficiency Ratio: {efficiency_proxy:.4f} (Threshold < 0.95)")
G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
print(f"Network Topology - Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}, Connectivity Metric: {float(nx.is_connected(G))}")
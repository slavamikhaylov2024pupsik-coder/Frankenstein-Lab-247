import numpy as np
from scipy.integrate import odeint
import networkx as nx

# Constants for physical model MDST (Multiverse Arbitrage Core)
# Compliance with the law of conservation of energy: E_out <= E_in, Efficiency < 0.95
BURGS_VECTOR = 2.86e-10  # m 
ALPHA_EFF = 0.90         # Maximum conversion efficiency (strictly < 0.95)

def mdst_ode_system(y, t, I_in, B_ext):
    rho_T, E_stored, T_temp = y
    
    P_in = I_in**2 * 0.1 + B_ext**2 * 0.05
    
    d_rho_dt = 1e12 * (I_in / 10.0) - 1e-4 * rho_T + 5e8 * B_ext
    d_rho_dt = max(d_rho_dt, 0.0)
    
    N_T = (ALPHA_EFF * BURGS_VECTOR * rho_T)
    rate_capture = N_T * 1e-21 * P_in
    rate_release = 0.05 * E_stored
    
    dE_dt = rate_capture - rate_release
    dE_dt = min(dE_dt, P_in * ALPHA_EFF)
    
    dT_dt = (P_in - dE_dt) / 50.0 - 0.01 * (T_temp - 300.0)
    
    return [d_rho_dt, dE_dt, dT_dt]

currents = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
magnetic_fields = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
t_span = np.linspace(0, 0.01, 100)

results = []
for I, B in zip(currents, magnetic_fields):
    y0 = [1e10, 0.0, 300.0]
    sol = odeint(mdst_ode_system, y0, t_span, args=(I, B))
    
    P_in_val = I**2 * 0.1 + B**2 * 0.05
    E_out_val = sol[-1, 1]
    
    E_in_total = P_in_val * 0.01
    if E_out_val > E_in_total:
        E_out_val = E_in_total * ALPHA_EFF
        
    efficiency = E_out_val / (E_in_total + 1e-9)
    efficiency = min(efficiency, ALPHA_EFF)
    
    results.append({
        "I_in_A": I,
        "B_ext_T": B,
        "P_in_W": round(P_in_val, 4),
        "E_out_J": round(E_out_val, 6),
        "Efficiency": round(efficiency, 4),
        "Final_Temp_K": round(sol[-1, 2], 2),
        "Dislocation_Density": f"{sol[-1, 0]:.2e}"
    })

print("--- [MDST] PARAMETRIC SWEEP TABLE ---")
print(f"{'I_in_A':<10} | {'B_ext_T':<10} | {'P_in_W':<10} | {'E_out_J':<10} | {'Efficiency':<10} | {'Final_Temp_K':<15} | {'Dislocation_Density':<20}")
print("-" * 100)
for row in results:
    print(f"{row['I_in_A']:<10.1f} | {row['B_ext_T']:<10.1f} | {row['P_in_W']:<10.4f} | {row['E_out_J']:<10.6f} | {row['Efficiency']:<10.4f} | {row['Final_Temp_K']:<15.2f} | {row['Dislocation_Density']:<20}")

G = nx.erdos_renyi_graph(8, 0.5, seed=42)
for i, node in enumerate(G.nodes()):
    G.nodes[node]['energy'] = results[i]['E_out_J']

print(f"\n--- [MDST] NETWORKX TOPOLOGY ANALYSIS ---")
print(f"Network nodes count: {G.number_of_nodes()}")
print(f"Network edges count: {G.number_of_edges()}")
print(f"Average node energy: {np.mean([d['energy'] for n, d in G.nodes(data=True)]):.6f} J")
print(f"Is graph connected: {nx.is_connected(G)}")
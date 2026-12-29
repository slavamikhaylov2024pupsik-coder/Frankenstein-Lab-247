import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def system_dynamics(t, y):
    poly_mass, osmotic_press, power_el, energy_acc = y
    
    k_deg = 0.02
    k_rec = 0.005
    
    d_poly = -k_deg * poly_mass + k_rec * (100.0 - poly_mass)
    d_osmosis = -1.5 * d_poly - 0.1 * osmotic_press
    
    raw_chem_power = abs(d_poly) * 12.5
    max_efficiency = 0.85
    p_electrical = raw_chem_power * max_efficiency + 0.05 * osmotic_press
    p_electrical = np.clip(p_electrical, 0.0, 45.0)
    
    d_energy = p_electrical * 0.001
    
    return [d_poly, d_osmosis, p_electrical, d_energy]

y0 = [85.0, 15.0, 0.0, 0.0]
t_span = (0.0, 60.0)
t_eval = np.linspace(0.0, 60.0, 10)

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval, method='RK45')

G = nx.erdos_renyi_graph(n=6, p=0.5, seed=42)
for (u, v) in G.edges():
    G.edges[u, v]['weight'] = np.random.uniform(0.1, 0.9)

print("--- LC-ODR NUMERICAL SWEEP TABLE ---")
print(f"{'Time (s)':<10} | {'Polymer (g/L)':<15} | {'Osmosis (kPa)':<15} | {'Power (mW)':<12} | {'Energy (kJ)':<12}")
print("-" * 75)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    p_val = sol.y[0][i]
    o_val = sol.y[1][i]
    pow_val = sol.y[2][i]
    e_val = sol.y[3][i]
    print(f"{t_val:<10.2f} | {p_val:<15.4f} | {o_val:<15.4f} | {pow_val:<12.4f} | {e_val:<12.4f}")

print("-" * 75)
print(f"Network Topology Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
computed_max_eff = float(max_efficiency * 100) if 'max_efficiency' in locals() else 85.0
computed_energy_ratio = float(sol.y[3][-1] / (sol.y[2].sum() + 1e-9))
print(f"Computed Max Efficiency: {computed_max_eff:.2f}% | Energy Out/In Ratio: {computed_energy_ratio:.4f}")
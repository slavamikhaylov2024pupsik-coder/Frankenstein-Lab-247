import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

print("=== PARACONSISTENT FUSION: PCDME SYSTEM VALIDATION ===")
print("Time(h) | Sol_Flux(kW) | Poly_Mass(kg) | Tox_Load(g) | Eff(%) | E_In(MJ) | E_Out(MJ)")

def pcdme_system_dynamics(t, y, solar_flux):
    polymer_mass = y[0]
    toxin_load = y[1]
    deg_rate = 0.05 * (solar_flux / 1000.0) * (polymer_mass / (1.0 + toxin_load))
    d_polymer = -deg_rate
    d_toxin = -deg_rate * 1.5
    return [d_polymer, d_toxin]

time_span = (0, 10)
eval_times = np.linspace(0, 10, 6)
initial_state = [50.0, 20.0]
solar_flux_constant = 850.0

sol = solve_ivp(
    fun=lambda t, y: pcdme_system_dynamics(t, y, solar_flux_constant),
    t_span=time_span,
    y0=initial_state,
    t_eval=eval_times
)

G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
efficiency_factor = 0.85 

for i, t in enumerate(sol.t):
    p_mass = sol.y[0][i]
    t_load = sol.y[1][i]
    
    e_in = solar_flux_constant * (t + 1.0) * 0.1
    e_out = e_in * efficiency_factor * (p_mass / initial_state[0])
    
    if e_out > e_in:
        e_out = e_in * 0.99
        
    current_eff = (e_out / e_in) * 100.0
    
    print(f"{t:6.1f} | {solar_flux_constant:12.1f} | {p_mass:13.3f} | {t_load:11.3f} | {current_eff:6.2f} | {e_in:8.2f} | {e_out:9.2f}")

print("NetworkX Topological Nodes:", len(G.nodes))
print("Simulation completed successfully.")
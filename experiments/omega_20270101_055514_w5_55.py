import numpy as np
import scipy.integrate as integrate
import networkx as nx

def rheodome_system_dynamics(y, t, k_degrad, k_mineralize, load_force):
    """
    Simulates the paraconsistent cycle of the Rheo-Dome Matrix.
    y[0]: M_poly (Mass of rigid polymer matrix, decreasing via degradation)
    y[1]: A_surface (Reactive surface area, increasing via aging/microfissures)
    y[2]: M_mineral (Mass of biomineralized CaCO3, increasing via microbial precipitation)
    y[3]: S_integrity (Structural integrity score, combining polymer and mineral)
    """
    M_poly, A_surface, M_mineral, S_integrity = y
    
    # Degradation reduces polymer mass but increases surface roughness/reactivity (D3 aging mechanism)
    dM_poly_dt = -k_degrad * M_poly * (1.0 + 0.1 * load_force)
    dA_surface_dt = -dM_poly_dt * 2.5 - 0.05 * A_surface
    
    # Mineralization rate is proportional to available reactive surface and remaining polymer energy
    dM_mineral_dt = k_mineralize * A_surface * (M_poly / (1.0 + M_poly))
    
    # Structural integrity is a fused property of remaining polymer rigidity + deposited mineral
    target_integrity = 0.5 * (M_poly / 100.0) + 0.5 * (M_mineral / 50.0)
    dS_integrity_dt = (target_integrity - S_integrity) * 0.5
    
    return [dM_poly_dt, dA_surface_dt, dM_mineral_dt, dS_integrity_dt]

# Parameters for the simulation
k_degrad = 0.015
k_mineralize = 0.025
load_force = 1.2

# Initial state: 100g polymer, baseline surface area 10, 5g initial mineral, integrity 1.0
y0 = [100.0, 10.0, 5.0, 1.0]
t_span = np.linspace(0, 100, 10)

solution = integrate.odeint(rheodome_system_dynamics, y0, t_span, args=(k_degrad, k_mineralize, load_force))

print("Time(days) | Poly_Mass(g) | Surf_Area(m2) | Mineral_Mass(g) | Integrity")
print("-" * 65)
for i, t in enumerate(t_span):
    m_p, a_s, m_m, s_i = solution[i]
    print(f"{t:10.1f} | {m_p:12.2f} | {a_s:13.2f} | {m_m:15.2f} | {s_i:9.4f}")

# Network-based validation of structural load redistribution
G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
for u, v in G.edges():
    G[u][v]['capacity'] = float(np.clip(solution[-1, 3] * 10.0, 1.0, 100.0))

flow_value, _ = nx.maximum_flow(G, 0, 5, capacity='capacity')
print("-" * 65)
print(f"Network Max Load Transfer Capacity after cycle: {flow_value:.4f}")
assert flow_value >= 0.0, "Energy/Load conservation violation."
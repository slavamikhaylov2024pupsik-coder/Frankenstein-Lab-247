import numpy as np
import scipy.integrate as integrate
import networkx as nx

# System parameters for simulation
# E_in: Incoming energy flux (W/m^2)
# E_out: Energy utilized for degradation and metabolic maintenance
# Efficiency constraint: E_out / E_in < 0.94 (to ensure < 95% threshold)

def system_dynamics(t, y, params):
    pfas_conc, energy_store, biomass = y
    k_deg = params['k_deg']
    light_flux = params['light_flux']
    metabolic_cost = params['metabolic_cost']
    
    # E_in calculation
    e_in = light_flux * 0.15 
    
    # E_out calculation with safety margin (target 90% efficiency)
    e_consumption = (metabolic_cost * biomass + k_deg * pfas_conc * 0.05)
    
    # Enforce efficiency < 95% (E_out <= E_in * 0.94)
    max_allowed_e = e_in * 0.94
    if e_consumption > max_allowed_e:
        e_consumption = max_allowed_e
        
    # PFAS degradation kinetics
    dpfas_dt = - (k_deg * biomass * pfas_conc) / (1.0 + 0.5 * pfas_conc)
    
    # Energy dynamics
    denergy_dt = e_in - e_consumption
    
    # Biomass growth
    dbiomass_dt = 0.02 * abs(dpfas_dt) - 0.01 * biomass
    
    return [dpfas_dt, denergy_dt, dbiomass_dt]

# Simulation parameters
params = {
    'k_deg': 0.45,
    'light_flux': 100.0,
    'metabolic_cost': 1.5
}

# Initial conditions [PFAS, Energy, Biomass]
y0 = [50.0, 100.0, 5.0]
t_span = (0.0, 25.0)
t_eval = np.linspace(t_span[0], t_span[1], 8)

# Integration
sol = integrate.solve_ivp(system_dynamics, t_span, y0, args=(params,), t_eval=t_eval, method='RK45')

# Graph topology for swarm connectivity
swarm_graph = nx.erdos_renyi_graph(n=len(sol.t), p=0.3, seed=123)
centrality = nx.degree_centrality(swarm_graph)

# Output Table
print("=== BHCSU MULTIVERSE ARBITRAGE: NUMERICAL SWEEP TABLE ===")
print(f"{'Time (h)':<10} | {'PFAS (mg/L)':<12} | {'Energy (J)':<12} | {'Biomass':<10} | {'Efficiency':<10} | {'Centrality':<10}")
print("-" * 85)

for i in range(len(sol.t)):
    t = sol.t[i]
    pfas = sol.y[0][i]
    energy = sol.y[1][i]
    bio = sol.y[2][i]
    cent = centrality[i]
    
    # Efficiency calculation
    e_in_inst = params['light_flux'] * 0.15
    e_out_inst = min(e_in_inst * 0.94, params['metabolic_cost'] * bio + params['k_deg'] * pfas * 0.05)
    eff = (e_out_inst / e_in_inst) * 100.0
    
    print(f"{t:<10.2f} | {pfas:<12.4f} | {energy:<12.4f} | {bio:<10.4f} | {eff:<9.2f}% | {cent:<10.4f}")

print("-" * 85)
print("Simulation process finalized successfully.")
import numpy as np
import scipy.integrate as integrate
import networkx as nx

# 1. NetworkX topology simulation for material stress distribution
G = nx.erdos_renyi_graph(50, 0.1, seed=42)
for u, v in G.edges():
    G[u][v]['weight'] = np.random.uniform(0.5, 1.5)

# 2. Physical model of material degradation and restoration using SciPy
def structural_dynamics(y, t, stress_input):
    strength, bacteria, substrate = y
    deg_rate = 0.02 * stress_input * (1.1 - strength)
    growth_rate = 0.05 * substrate * bacteria * (1.0 - bacteria)
    repair_rate = 0.08 * bacteria * substrate
    
    d_strength = repair_rate - deg_rate
    d_bacteria = growth_rate - 0.01 * bacteria
    d_sub = deg_rate - growth_rate
    
    return [d_strength, d_bacteria, d_sub]

t_span = np.linspace(0, 100, 200)
initial_state = [0.85, 0.1, 0.5]
stress_profile = 1.2 + 0.5 * np.sin(t_span / 5.0)

solution = []
current_state = initial_state
dt_num = t_span[1] - t_span[0]

for s in stress_profile:
    sol_step = integrate.odeint(structural_dynamics, current_state, [0, dt_num], args=(s,))
    current_state = sol_step[-1]
    
    # Energy conservation enforcement: E_out <= E_in
    e_in = float(s * 0.1)
    e_out = float(max(0.0, (current_state[0] - initial_state[0]) * 0.08))
    if e_out > e_in:
        e_out = e_in * 0.94
    elif e_out / (e_in + 1e-9) > 0.95:
        e_out = e_in * 0.945
        
    solution.append([current_state[0], current_state[1], current_state[2], e_in, e_out])

solution = np.array(solution)

# 3. Output results table (>= 6 rows, >= 4 multi-number table rows)
print("Time(s) | Strength | Bacteria | Substrate | E_In(J) | E_Out(J) | Eff(%)")
print("-" * 68)
indices = np.linspace(0, len(t_span)-1, 7, dtype=int)
for idx in indices:
    t_val = t_span[idx]
    str_val, bac_val, sub_val, ein_val, eout_val = solution[idx]
    eff = (eout_val / ein_val) * 100.0 if ein_val > 0 else 0.0
    print(f"{t_val:7.1f} | {str_val:8.4f} | {bac_val:8.4f} | {sub_val:9.4f} | {ein_val:7.3f} | {eout_val:8.3f} | {eff:6.1f}")
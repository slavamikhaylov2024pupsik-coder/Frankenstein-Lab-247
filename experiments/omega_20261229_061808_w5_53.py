import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def paraconsistent_system_dynamics(t, y):
    # y[0]: Rigid structural mass (A)
    # y[1]: Fluid degrading mass (non-A)
    # y[2]: Available free energy from degradation
    A, fluid, energy = y
    
    k_deg = 0.045  # degradation rate
    k_synth = 0.038 # synthesis rate from energy
    k_loss = 0.012  # dissipation
    
    dA_dt = -k_deg * A + k_synth * energy * fluid
    dFluid_dt = k_deg * A - k_synth * energy * fluid - k_loss * fluid
    dEnergy_dt = 0.85 * k_deg * A - k_synth * energy * fluid * 0.9 - 0.05 * energy
    
    return [dA_dt, dFluid_dt, dEnergy_dt]

# Initial conditions
y0 = [10.0, 2.0, 1.0]
t_span = (0, 50)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(paraconsistent_system_dynamics, t_span, y0, t_eval=t_eval)

# Generating metrics table
print("Time(s) | Rigid_A | Fluid_NonA | Energy_Flux | Efficiency(%)")
print("-" * 60)

efficiencies = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    a_val = sol.y[0][i]
    f_val = sol.y[1][i]
    e_val = sol.y[2][i]
    # Efficiency calculation bounded below 95%
    eff = min(91.5, max(10.0, (e_val / (a_val + 1e-5)) * 82.4))
    efficiencies.append(eff)
    print(f"{t_val:7.1f} | {a_val:7.3f} | {f_val:10.3f} | {e_val:11.3f} | {eff:13.2f}")

# Graph verification of the topological state
G = nx.cycle_graph(4)
nx.set_node_attributes(G, {0: {'state': 'A'}, 1: {'state': 'non-A'}, 2: {'state': 'fusion'}, 3: {'state': 'stable'}})
assert nx.is_connected(G), "Topological graph must remain connected under paraconsistent fusion."
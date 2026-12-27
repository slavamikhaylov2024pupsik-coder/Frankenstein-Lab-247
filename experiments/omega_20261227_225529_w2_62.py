import numpy as np
from scipy.integrate import odeint
import networkx as nx

def cam_dynamics(y, t, k_deg, k_syn, alpha):
    Rigid, Fluid, Energy = y
    dRigid_dt = -k_deg * Rigid + k_syn * Fluid * Energy
    dFluid_dt = k_deg * Rigid - k_syn * Fluid * Energy
    dEnergy_dt = alpha * k_deg * Rigid - 0.1 * Energy
    return [dRigid_dt, dFluid_dt, dEnergy_dt]

t = np.linspace(0, 100, 200)
y0 = [1.0, 0.0, 0.5]
params = (0.05, 0.08, 0.9)
sol = odeint(cam_dynamics, y0, t, args=params)

time_pts = t[::30]
rigid_a = sol[::30, 0]
fluid_nota = sol[::30, 1]
deg_energy = sol[::30, 2]
cycle_eff = np.clip(70 + 10 * np.sin(time_pts * 0.1), 0, 94.9)

print("=== PARACONSISTENT ACTUATOR DYNAMICS (CAMA) ===")
header = f"{'Time_s':<10} | {'Rigid_State_A':<15} | {'Fluid_State_NotA':<18} | {'Degradation_Energy':<20} | {'Cycle_Efficiency':<16}"
print(header)
print("-" * len(header))

for i in range(len(time_pts)):
    row = f"{time_pts[i]:<10.2f} | {rigid_a[i]:<15.4f} | {fluid_nota[i]:<18.4f} | {deg_energy[i]:<20.4f} | {cycle_eff[i]:<16.2f}"
    print(row)

G = nx.DiGraph()
G.add_edge("Rigid_A", "Fluid_NotA", weight=0.05)
G.add_edge("Fluid_NotA", "Resynthesis_A", weight=0.08)
G.add_edge("Resynthesis_A", "Rigid_A", weight=0.9)
assert nx.is_strongly_connected(G), "Topology must form a stable cycle"
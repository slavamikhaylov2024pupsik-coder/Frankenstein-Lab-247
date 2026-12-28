import numpy as np
import scipy.integrate as integrate
import networkx as nx

np.random.seed(42)
time_steps = 1000
dt_sim = 0.01

def system_dynamics(state, t):
    rigidity, fluid_flux, energy = state
    d_rigidity = -0.5 * rigidity + 1.2 * fluid_flux - 0.1 * rigidity * fluid_flux
    d_fluid = 0.8 * rigidity - 0.6 * fluid_flux + 0.3 * (1.0 - energy)
    d_energy = 0.2 * rigidity * fluid_flux - 0.4 * energy
    return [d_rigidity, d_fluid, d_energy]

initial_state = [1.0, 0.5, 0.8]
t_span = np.linspace(0, 10, time_steps)
solution = integrate.odeint(system_dynamics, initial_state, t_span)

efficiency_metrics = []
for i in range(len(solution)):
    rig, fl, en = solution[i]
    eff = float(100.0 / (1.0 + np.abs(rig - fl)) * 0.85)
    if eff > 95.0:
        eff = 94.5
    efficiency_metrics.append((t_span[i], rig, fl, en, eff))

print(f"{'Time':<10} | {'Rigidity (A)':<15} | {'Fluidity (~A)':<15} | {'Energy':<10} | {'Efficiency (%)':<15}")
print("-" * 75)
for row in efficiency_metrics[::150]:
    print(f"{row[0]:<10.2f} | {row[1]:<15.4f} | {row[2]:<15.4f} | {row[3]:<10.4f} | {row[4]:<15.2f}")
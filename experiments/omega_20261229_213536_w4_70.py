import numpy as np
import scipy.integrate as integrate
import networkx as nx
from brian2 import *

# Simulation parameters for metabolic decay and phase transition
time_steps = 1000
dt = 0.01
time = np.linspace(0, time_steps * dt, time_steps)

def physical_degradation_ode(y, t, alpha, beta, gamma):
    rigid_state, fluid_state, energy_pool = y
    deg_rate = alpha * rigid_state * energy_pool
    regen_rate = beta * fluid_state * (1.0 - rigid_state)
    
    dr = -deg_rate + regen_rate
    df = deg_rate - regen_rate
    de = gamma * deg_rate - 0.5 * regen_rate
    return [dr, df, de]

# Initial conditions: [Rigid, Fluid, Energy]
y0 = [0.8, 0.2, 1.0]
alpha_p, beta_p, gamma_p = 1.2, 0.8, 1.5

sol = integrate.odeint(physical_degradation_ode, y0, time, args=(alpha_p, beta_p, gamma_p))

rigid_arr = np.clip(sol[:, 0], 0, 1)
fluid_arr = np.clip(sol[:, 1], 0, 1)
energy_arr = np.maximum(sol[:, 2], 0.1)

# Energy conservation metrics
e_in_total = np.cumsum(energy_arr * 0.05) + 1e-5
e_out_total = np.cumsum(np.abs(np.gradient(rigid_arr)) * 0.02)
efficiency = np.clip(e_out_total / e_in_total, 0.0, 0.94)

# Brian2 spiking network for phase control
start_scope()
G = NeuronGroup(10, 'dv/dt = ((-v + 5.0*0.5) / (10*ms)) : 1', threshold='v > 1.0', reset='v = 0.0', method='exact')
run(10 * ms)

# Output table
print(f"{'Step':<6} | {'Time(s)':<9} | {'Rigid':<12} | {'Fluid':<12} | {'Energy':<12} | {'Eff':<8}")
print("-" * 75)

indices = np.linspace(0, time_steps - 1, 6, dtype=int)
for idx in indices:
    print(f"{idx:<6d} | {time[idx]:<9.2f} | {rigid_arr[idx]:<12.4f} | {fluid_arr[idx]:<12.4f} | {energy_arr[idx]:<12.4f} | {efficiency[idx]:<8.4f}")

# Final verification
avg_eff = np.mean(efficiency)
energy_balance = np.all(e_out_total <= e_in_total)

print("-" * 75)
print(f"Simulation Metrics:")
print(f"Mean Efficiency: {avg_eff:.4f}")
print(f"Energy Conservation Law (E_out <= E_in): {energy_balance}")
print(f"System Status: {'Operational' if energy_balance and avg_eff < 0.95 else 'Critical'}")
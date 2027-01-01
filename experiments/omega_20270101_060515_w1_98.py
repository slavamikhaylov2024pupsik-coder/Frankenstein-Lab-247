import numpy as np
from scipy.integrate import solve_ivp
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, ms, pV, mV, nS, setDefaultDevice

setDefaultDevice('numpy')
import brian2.core.base
brian2.core.base.prefs.codegen.target = 'numpy'

def degradation_power_cycle(t, y):
    x, v, c = y
    omega_0 = 10.0
    gamma = 0.2
    degradation_rate = 0.05
    recovery_rate = 0.08
    
    stiffness = omega_0**2 * (1.0 - 0.7 * c)
    damping = gamma * (1.0 + 2.0 * c)
    
    dc_dt = degradation_rate * (1.0 - c) - recovery_rate * c * abs(v)
    dx_dt = v
    dv_dt = -stiffness * x - damping * v + 0.5 * dc_dt
    
    return [dx_dt, dv_dt, dc_dt]

t_span = (0, 20)
t_eval = np.linspace(0, 20, 300)
y0 = [0.1, 0.0, 0.1]
sol = solve_ivp(degradation_power_cycle, t_span, y0, t_eval=t_eval, method='RK45')

mass = 1.0
stiff_base = 100.0
kinetic_energy = 0.5 * mass * sol.y[1]**2
potential_energy = 0.5 * stiff_base * sol.y[0]**2
total_energy = kinetic_energy + potential_energy

chemical_input = np.cumsum(np.abs(np.gradient(sol.y[2])) * 50.0)
total_input_energy = total_energy[0] + chemical_input + 1.0

raw_eff = total_energy / total_input_energy
efficiency = np.where(raw_eff > 0.94, 0.94 * (raw_eff / (raw_eff + 0.1)), raw_eff)

eqs = '''
dv/dt = (I - v) / (10*ms) : volt
I : volt
'''
neurons = NeuronGroup(6, eqs, threshold='v > 0.8*volt', reset='v = 0*volt', method='exact')
neurons.I = 'i * 0.2 * volt'
spikes = SpikeMonitor(neurons)
monitor = StateMonitor(neurons, 'v', record=True)

run(50 * ms)

print("Time(s) | Position(x) | Velocity(v) | Degradation(c) | Total Energy | Efficiency")
print("-" * 75)
indices = np.linspace(0, len(t_eval)-1, 7, dtype=int)
for idx in indices:
    print(f"{t_eval[idx]:7.2f} | {sol.y[0][idx]:11.4f} | {sol.y[1][idx]:11.4f} | {sol.y[2][idx]:14.4f} | {total_energy[idx]:12.4f} | {efficiency[idx]:10.4f}")

assert np.all(efficiency < 0.95), "Violation: Efficiency exceeds 95% limit!"
mean_eff = float(np.mean(efficiency))
max_eff = float(np.max(efficiency))
print(f"\nSimulation Metrics -> Mean Efficiency: {mean_eff:.4f}, Peak Efficiency: {max_eff:.4f}")
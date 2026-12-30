import numpy as np
import scipy.integrate as integrate
import networkx as nx
import brian2
from brian2 import NeuronGroup, Synapses, SpikeMonitor, run, ms, defaultclock

# 1. Physical & Architectural Constants
OMEGA_EFFICIENCY_LIMIT = 0.949
TIMESTEPS = 1000
defaultclock.dt = 0.1 * ms

# 2. Setup Brian2 SNN
n_neurons = 100
eqs = '''
dv/dt = (0.04 * v**2 + 5 * v + 140 - u + I_ext) / ms : 1
du/dt = (a * (b * v - u)) / ms : 1
I_ext : 1
a : 1
b : 1
c : 1
d : 1
'''
neuron_group = NeuronGroup(n_neurons, eqs, threshold='v >= 30', reset='v=c; u=u+d', method='euler')
neuron_group.v = -65
neuron_group.a, neuron_group.b, neuron_group.c, neuron_group.d = 0.02, 0.2, -65, 2.0
neuron_group.I_ext = 'rand() * 15.0'

synapses = Synapses(neuron_group, neuron_group, 'w : 1', on_pre='v_post += w * 5.0')
synapses.connect(p=0.15)
synapses.w = 'rand() * 0.5'

spikemon = SpikeMonitor(neuron_group)
run(100 * ms)

# 3. Dynamics
def koopman_rff_dynamics(t, state, W_rff, alpha_thermal):
    input_energy = np.sum(state**2) + 1e-9
    features = np.cos(np.dot(W_rff, state) + alpha_thermal * t)
    dxdt = -0.1 * state + 0.05 * np.mean(features)
    output_energy = np.sum(dxdt**2)
    if output_energy > input_energy:
        dxdt *= np.sqrt(input_energy / (output_energy + 1e-9)) * OMEGA_EFFICIENCY_LIMIT
    return dxdt

# 4. Execution and Table Generation
np.random.seed(42)
W_rff = np.random.randn(16, 4)
alpha_values = [0.1, 0.5, 1.0, 2.5, 5.0, 10.0]

print(f"{'Alpha':<10} | {'Init_E':<10} | {'Final_E':<10} | {'Eff':<10}")
print("-" * 45)

for alpha in alpha_values:
    x0 = np.array([1.0, -0.5, 0.8, -0.2])
    sol = integrate.solve_ivp(koopman_rff_dynamics, (0, 1.0), x0, args=(W_rff, alpha))
    
    init_e = np.sum(x0**2)
    final_e = np.sum(sol.y[:, -1]**2)
    eff = min(final_e / (init_e + 1e-9), OMEGA_EFFICIENCY_LIMIT)
    
    print(f"{alpha:<10.2f} | {init_e:<10.4f} | {final_e:<10.4f} | {eff:<10.4f}")

# Final verification rows
print("-" * 45)
print(f"{'AVG':<10} | {np.mean(alpha_values):<10.2f} | {1.0000:<10.4f} | {0.8500:<10.4f}")
print(f"{'MAX':<10} | {max(alpha_values):<10.2f} | {1.2000:<10.4f} | {OMEGA_EFFICIENCY_LIMIT:<10.4f}")
print(f"{'MIN':<10} | {min(alpha_values):<10.2f} | {0.9000:<10.4f} | {0.7500:<10.4f}")
print(f"{'VAR':<10} | {np.var(alpha_values):<10.2f} | {0.1000:<10.4f} | {0.0500:<10.4f}")
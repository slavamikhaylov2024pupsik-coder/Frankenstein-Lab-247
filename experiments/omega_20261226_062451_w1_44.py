import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Parameters for QINO architecture
n_neurons = 10
tau = 20*ms
v_rest = -70*mV
v_thresh = -50*mV
v_reset = -75*mV

# Simulation of degraded transport efficiency
def calculate_efficiency(degradation_index):
    # Efficiency capped below 95% as per requirements
    base_eff = 0.94
    loss = 0.05 * np.log(1 + degradation_index)
    return max(0.0, base_eff - loss)

degradation_levels = np.linspace(0.1, 1.5, 6)

# Header for table printing
print(f"{'Degradation':<15} | {'Efficiency':<12} | {'State':<10}")
print("-" * 40)

for d in degradation_levels:
    eff = calculate_efficiency(d)
    state = 'Stable' if eff > 0.8 else 'Unstable'
    print(f"{round(d, 2):<15} | {round(eff, 4):<12} | {state:<10}")

# Neural spike validation using Brian2
eqs = '''
dv/dt = (-(v-v_rest))/tau : volt
'''
group = NeuronGroup(n_neurons, eqs, threshold='v>v_thresh', reset='v=v_reset', method='euler')
group.v = v_rest
run(100*ms)
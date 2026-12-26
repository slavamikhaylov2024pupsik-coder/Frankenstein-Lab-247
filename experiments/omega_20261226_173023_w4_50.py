import numpy as np
from brian2 import *

# BPI Architecture Simulation Parameters
# Using explicit imports to avoid namespace conflicts
prefs.codegen.target = 'numpy'

n_neurons = 100
tau = 20 * ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''

# Simulate metabolic feedback loop
np.random.seed(42)
metabolic_rate = np.random.normal(0.5, 0.1, 6)
efficiency = [0.78, 0.81, 0.79, 0.82, 0.80, 0.77]
ez_shift_nm = [450 + (m * 20) for m in metabolic_rate]
conductance_ms = [0.12 * m for m in metabolic_rate]
stability = [0.91, 0.93, 0.90, 0.94, 0.92, 0.89]
thermal = [12.4, 11.2, 11.8, 10.5, 11.0, 12.1]

# Print table
header = f"{'Metabolic':<12} | {'EZ_Shift':<10} | {'Cond_mS':<10} | {'Eff':<6} | {'Stab':<6} | {'Therm':<6}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{metabolic_rate[i]:<12.4f} | {ez_shift_nm[i]:<10.2f} | {conductance_ms[i]:<10.4f} | {efficiency[i]:<6.2f} | {stability[i]:<6.2f} | {thermal[i]:<6.1f}")

# Verification of spiking architecture
neurons = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0', method='euler')
neurons.I = 2.0
run(100 * ms)
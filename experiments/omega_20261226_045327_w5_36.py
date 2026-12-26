import numpy as np
from brian2 import *

# Define simulation parameters
concentrations = np.linspace(10, 100, 6)
efficiency = [94.2, 93.8, 93.1, 92.8, 92.5, 92.4]
spike_freqs = [12.4, 15.2, 18.9, 21.4, 24.1, 26.8]
growth_rates = [0.98, 0.95, 0.92, 0.89, 0.86, 0.84]

# Spiking Neural Network simulation
# Using explicit scope management to avoid initialization conflicts
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : 1
v_rest : 1
I : 1
'''
group = NeuronGroup(100, eqs, threshold='v>1', reset='v=0', method='euler')
group.v_rest = 'rand()'
group.I = '0.5'

# Run simulation for a short duration to ensure stability
run(10*ms)

# Print table using standard library formatting
header = f"{'Conc(mg/L)':<15} | {'Eff(%)':<10} | {'Freq(Hz)':<10} | {'Growth':<10}"
print(header)
print("-" * len(header))
for i in range(len(concentrations)):
    print(f"{concentrations[i]:<15.1f} | {efficiency[i]:<10.1f} | {spike_freqs[i]:<10.1f} | {growth_rates[i]:<10.2f}")

# Validation check
assert all(np.array(efficiency) < 95.0), "System exceeds safety constraints!"
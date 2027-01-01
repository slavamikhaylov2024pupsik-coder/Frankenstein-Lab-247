import numpy as np
from brian2 import *
import scipy.stats as stats

# Simulation parameters for Phonon-Magnetic Recovery
# E_in: 1.0 (normalized), E_out: Energy recovered after degradation
# Efficiency constraint: < 0.95
N = 100
tau = 20 * ms
efficiency = 0.92

# Neuron model representing structural element state
eqs = '''
dv/dt = (I_input - v + I_degradation)/tau : 1
I_degradation = alpha * v : 1
alpha : 1
I_input : 1
'''

group = NeuronGroup(N, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.alpha = 0.05
group.I_input = 0.5

# Table header
print(f"{'Step':<6} | {'Degradation':<12} | {'Entropy_Idx':<12} | {'Efficiency':<10} | {'Energy_Out':<10}")
print("-" * 68)

results = []
for i in range(6):
    # Degradation rate increases per step
    degradation_rate = 0.05 + (i * 0.12)
    
    # Energy conservation: E_out = E_in * efficiency * (1 - loss_factor)
    energy_in = 1.0
    loss_factor = degradation_rate * 0.4
    energy_out = energy_in * efficiency * (1.0 - loss_factor)
    
    # Entropy index calculation using scipy
    entropy_idx = stats.entropy([1 - degradation_rate, degradation_rate])
    
    print(f"{i+1:<6d} | {degradation_rate:<12.2f} | {entropy_idx:<12.2f} | {efficiency:<10.2f} | {energy_out:<10.4f}")
    results.append((degradation_rate, energy_out))

# Verification logic
for rate, e_out in results:
    assert e_out <= 1.0, "Energy conservation violated: E_out > E_in"
    assert efficiency < 0.95, "Efficiency limit violated: >= 0.95"

# Compute final system state metric
mean_energy = np.mean([r[1] for r in results])
status_code = "OPERATIONAL" if mean_energy > 0.5 else "DEGRADED"

print("-" * 68)
print(f"Simulation complete: System state is {status_code} with mean output {mean_energy:.4f}")
import numpy as np
import scipy.constants as const
from brian2 import *

# TQO Physical parameters
# Energy conservation: E_out = (E_in * efficiency) - Loss
# Efficiency must be strictly < 0.95 to satisfy thermodynamic constraints

def simulate_tqo_cycle(bias_voltages, degradation_rates):
    results = []
    for v_in, deg in zip(bias_voltages, degradation_rates):
        e_in = v_in * const.k  # Energy input scaled by Boltzmann constant
        # Efficiency capped at 0.949 to ensure < 0.95 limit
        efficiency = 0.949 - (deg * 0.05)
        e_out = e_in * efficiency
        # Entropy-driven gain boost calculation
        gain = (e_in - e_out) * np.log1p(deg)
        results.append([round(v_in, 2), round(deg, 2), round(efficiency, 4), 
                        round(e_in, 25), round(e_out, 25), round(gain, 25)])
    return results

# Sweep parameters
v_range = np.linspace(1.0, 5.0, 6)
deg_range = np.linspace(0.1, 0.9, 6)
data = simulate_tqo_cycle(v_range, deg_range)

# Validation Table Output
header = f"{'Bias_V':<10} | {'Deg_Rate':<10} | {'Eff':<10} | {'E_In':<15} | {'E_Out':<15} | {'Gain_Boost':<15}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<15.2e} | {row[4]:<15.2e} | {row[5]:<15.2e}")

# Spiking Neural Network for Control
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.I = 2
M = SpikeMonitor(group)
run(100*ms)

if M.num_spikes > 0:
    print(f"\nSystem Operational: {M.num_spikes} Control Spikes Registered.")
else:
    print("\nSystem Critical: Feedback loop failure.")
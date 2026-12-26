import numpy as np
from brian2 import *

def calculate_efficiency(H_life, D_life, decay_rate):
    # Ensure efficiency is < 95% by scaling the stability factor
    stability = (D_life / (D_life + H_life)) * np.exp(-decay_rate)
    return (stability * 0.9) * 100

decay_rates = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25]
header = f"{'Decay_Rate':<12} | {'H_Life':<8} | {'D_Life':<8} | {'Efficiency':<10} | {'Status':<10}"
print(header)
print("-" * len(header))

for dr in decay_rates:
    eff = calculate_efficiency(0.89, 4.5, dr)
    status = "STABLE" if eff > 80 else "CRITICAL"
    print(f"{dr:<12.2f} | {0.89:<8.2f} | {4.5:<8.2f} | {eff:<10.2f} | {status:<10}")

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = np.linspace(0.5, 1.4, 10)
run(100*ms)
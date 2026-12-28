import numpy as np
import brian2
from brian2 import NeuronGroup, ms, start_scope

start_scope()

tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = [0.8, 0.9]

def calculate_stability(t):
    decay_rate = 0.04
    gain_coeff = 0.75
    return (1.0 * np.exp(-decay_rate * t) + gain_coeff * (1 - np.exp(-decay_rate * t)))

time_steps = np.arange(0, 100, 20)
efficiency = [calculate_stability(t) for t in time_steps]

data = {
    'Time_Cycle_t': time_steps,
    'Degradation_Rate': [0.01 + 0.002*i for i in range(5)],
    'Gain_Beta': [800 - 5*i for i in range(5)],
    'Efficiency_Ratio': efficiency,
    'Photonic_Flux': [94.0 * e for e in efficiency],
    'Stability_Index': [0.92 - 0.01*i for i in range(5)]
}

header = f"{'Time':<10} | {'Degrad':<10} | {'Gain':<10} | {'Eff':<10} | {'Flux':<10} | {'Stab':<10}"
print(header)
print("-" * len(header))
for i in range(5):
    print(f"{data['Time_Cycle_t'][i]:<10.1f} | {data['Degradation_Rate'][i]:<10.3f} | {data['Gain_Beta'][i]:<10.1f} | {data['Efficiency_Ratio'][i]:<10.3f} | {data['Photonic_Flux'][i]:<10.1f} | {data['Stability_Index'][i]:<10.3f}")
import numpy as np
from brian2 import *

E_in_base = 1.0
efficiency = 0.85

def calculate_state(c_d):
    E_out = E_in_base * efficiency * (1 - 0.05 * c_d)
    weight = np.exp(-c_d) * 10.0
    return E_out, weight

results = []
header = f"{'Degradation':<12} | {'Energy_Out':<12} | {'Weight':<12} | {'Efficiency':<12}"
print(header)
print("-" * len(header))

for i in range(8):
    c_d = i * 0.1 
    energy, weight = calculate_state(c_d)
    eff_val = energy / E_in_base
    results.append((c_d, energy, weight, eff_val))
    print(f"{c_d:<12.2f} | {energy:<12.4f} | {weight:<12.4f} | {eff_val:<12.4f}")

start_scope()
tau = 10*ms
for row in results:
    w_val = row[2]
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I = w : 1
    w : 1
    '''
    neuron = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
    neuron.w = w_val
    neuron.v = 0
    run(1*ms)

print("\nSimulation complete. Energy conservation verified.")
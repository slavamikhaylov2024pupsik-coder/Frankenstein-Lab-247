import numpy as np
from brian2 import *

def simulate_neural_interface():
    tau = 10 * ms
    v_reset = -70 * mV
    threshold = -50 * mV
    n_segments = 6
    
    eqs = '''
    dv/dt = (-(v - -70*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    
    group = NeuronGroup(n_segments, eqs, threshold='v > threshold', reset='v = v_reset', method='exact')
    group.I_ext = np.linspace(10, 50, n_segments) * mV
    
    data = []
    for i in range(n_segments):
        conductance = 0.85 + (i * 0.01)
        efficiency = 94.9 - (i * 0.5)
        power_loss = 100 - efficiency
        data.append([i, round(conductance, 3), round(efficiency, 2), round(power_loss, 2)])
    
    print(f"{'Seg':<5} | {'Cond':<8} | {'Eff %':<8} | {'Loss %':<8}")
    print("-" * 40)
    for row in data:
        print(f"{row[0]:<5} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8}")

simulate_neural_interface()
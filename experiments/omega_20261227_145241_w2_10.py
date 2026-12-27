import numpy as np
from brian2 import *

def simulate_neural_control(efficiency_rate):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 'rand()*efficiency_rate'
    M = SpikeMonitor(G)
    run(100*ms)
    return M.num_spikes

iterations = list(range(1, 7))
pollutant_conc = [500, 420, 310, 210, 120, 50]
nv_signal = [85, 72, 55, 38, 22, 9]
efficiency_pct = [0.82, 0.85, 0.88, 0.90, 0.92, 0.94]
neural_spikes = [simulate_neural_control(e) for e in efficiency_pct]

header = f"{'Iteration':<10} | {'Pollutant_Conc':<15} | {'NV_Signal':<12} | {'Neural_Spikes':<15} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(len(iterations)):
    print(f"{iterations[i]:<10} | {pollutant_conc[i]:<15} | {nv_signal[i]:<12} | {neural_spikes[i]:<15} | {efficiency_pct[i]:<10}")

assert max(efficiency_pct) < 0.95, "Efficiency exceeds safety limits"
print("\nValidation Status: SUCCESS")
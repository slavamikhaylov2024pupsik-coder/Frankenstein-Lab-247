import numpy as np
import pandas as pd
from brian2 import *

# Define system parameters: Degradation vs Rigidity Cycle
# D_rate: rate of structural decay, S_eff: efficiency of structural repair
def simulate_cycle(d_rate, s_eff, cycles=10):
    data = []
    rigidity = 1.0
    for i in range(cycles):
        decay = rigidity * d_rate
        repair = (1 - rigidity) * s_eff
        rigidity = rigidity - decay + repair
        efficiency = (repair / (decay + 1e-6)) * 0.95
        data.append([i, round(rigidity, 4), round(decay, 4), round(repair, 4), round(efficiency, 3)])
    return data

results = simulate_cycle(0.15, 0.12)
df = pd.DataFrame(results, columns=["Cycle", "Rigidity_Index", "Decay_Magnitude", "Repair_Magnitude", "Efficiency"])

print(df.to_string(index=False))

# Neural spiking simulation (LIF model reflecting the contradiction)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - 0.5) + I)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = 0.8
run(100*ms)
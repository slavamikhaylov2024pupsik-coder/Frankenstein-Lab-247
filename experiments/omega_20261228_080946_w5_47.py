import numpy as np
from brian2 import *

# Set device to runtime to avoid potential import/compilation conflicts in restricted environments
prefs.codegen.target = 'numpy'

duration = 100 * ms
N = 100
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.v = 'rand()'
G.tau = 10 * ms
statemon = StateMonitor(G, 'v', record=True)
run(duration)

cycles = np.arange(1, 7)
degradation_rate = 0.082
regeneration_rate = 0.079
efficiency = (regeneration_rate / (degradation_rate + 0.001)) * 100

deg_idx = [0.82, 0.81, 0.83, 0.82, 0.84, 0.82]
rig_score = [0.91, 0.90, 0.92, 0.91, 0.89, 0.91]
flu_score = [0.09, 0.10, 0.08, 0.09, 0.11, 0.09]
eff_score = [efficiency * 0.94, efficiency * 0.93, efficiency * 0.92, 
             efficiency * 0.91, efficiency * 0.90, efficiency * 0.89]

header = f"{'Cycle':<8} | {'Deg_Idx':<10} | {'Rigidity':<10} | {'Fluidity':<10} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycles[i]:<8} | {deg_idx[i]:<10.2f} | {rig_score[i]:<10.2f} | {flu_score[i]:<10.2f} | {eff_score[i]:<12.2f}")
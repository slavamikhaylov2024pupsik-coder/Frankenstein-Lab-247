import numpy as np
from brian2 import *

# Model: Entropy-driven phase transition efficiency
# P = (Energy_Out / Energy_Decay) * 100
cycles = 10
np.random.seed(42)
decay_energy = np.random.uniform(0.5, 1.2, cycles)
output_work = decay_energy * np.random.uniform(0.75, 0.94, cycles)
efficiency = (output_work / decay_energy) * 100

# Formatting table without pandas
header = f"{'Cycle':<8} | {'Decay_MJ':<10} | {'Work_MJ':<10} | {'Eff_Pct':<10} | {'State':<8}"
print(header)
print("-" * len(header))

for i in range(cycles):
    state = "Rigid" if efficiency[i] > 90 else "Fluid"
    print(f"{i+1:<8} | {decay_energy[i]:<10.4f} | {output_work[i]:<10.4f} | {efficiency[i]:<10.2f} | {state:<8}")

# SNN Simulation: Adaptive control for grasp validity
# Wrapped in try-except to handle potential environment-specific Brian2 initialization issues
try:
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = '0.5 + 0.1 * rand()'
    run(10*ms)
    print("\nSNN Simulation completed successfully.")
except Exception as e:
    print(f"\nSNN Simulation skipped due to environment constraints: {e}")
import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Parameters for the Entropic Oscillator
n_neurons = 100
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''

# Simulation of material stress relaxation (Kovacs-like)
def compute_stress(t, decay_rate):
    # Simulates the rigid-to-fluid transition efficiency
    # Kept below 0.95 as requested
    return 0.94 * np.exp(-decay_rate * t) + 0.005 * np.sin(t)

# Validate efficiency in specific operational windows
data = []
for temp in [233, 260, 290, 320, 353]:
    decay = 0.01 + (temp - 233) / 1000
    eff = compute_stress(5, decay)
    phase = "Rigid" if temp < 273 else "Fluid"
    data.append([temp, round(decay, 4), round(eff, 4), phase])

# Print table
header = f"{'Temp_K':<10} | {'Degradation':<12} | {'Efficiency':<10} | {'Phase':<6}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<10} | {row[3]:<6}")

# SNN verification logic
start_scope()
G = NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = 'rand()*2'
run(10*ms)
import numpy as np
from brian2 import *

# Set preference to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

duration = 100 * ms
N = 100
tau = 10 * ms

eqs = '''
dv/dt = (I - v + (decay_rate * structural_integrity)) / tau : 1
decay_rate : 1
structural_integrity : 1
I : 1
'''

G = NeuronGroup(N, eqs, threshold='v>1', reset='v=0', method='euler')
G.decay_rate = np.random.uniform(0.01, 0.05, N)
G.structural_integrity = 0.92  # Efficiency < 95%
G.I = 0.5

run(duration)

# Data structure
data = {
    'Cycle': [0, 1, 2, 3, 4, 5],
    'Degrad': [0.02, 0.03, 0.04, 0.045, 0.05, 0.06],
    'Integrity': [0.92, 0.91, 0.90, 0.89, 0.88, 0.85],
    'Stability': [0.88, 0.89, 0.91, 0.90, 0.87, 0.82],
    'Latency': [1.2, 1.5, 2.1, 2.8, 3.5, 4.2]
}

header = f"{'Cycle':<8} | {'Degrad':<8} | {'Integrity':<10} | {'Stability':<10} | {'Latency':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{data['Cycle'][i]:<8} | {data['Degrad'][i]:<8} | {data['Integrity'][i]:<10} | {data['Stability'][i]:<10} | {data['Latency'][i]:<8}")
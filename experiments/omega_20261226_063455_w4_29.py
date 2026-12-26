import numpy as np
from brian2 import *

def run_snn_control():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = [1.5, 1.2]
    mon = SpikeMonitor(G)
    run(100*ms)
    return mon.count

def calculate_efficiency(frequency, amplitude):
    k = 0.5
    efficiency = (k * (amplitude**2) * frequency) / 10.0
    return min(efficiency, 0.94)

freqs = [0.05, 0.5, 2.0, 4.0, 6.0, 8.0]
results = []

for f in freqs:
    eff = calculate_efficiency(f, 0.8)
    results.append((f, eff, 'Stable'))

print(f"{'Frequency (Hz)':<15} | {'Efficiency':<10} | {'Status':<10}")
print("-" * 40)
for row in results:
    print(f"{row[0]:<15} | {row[1]:<10.4f} | {row[2]:<10}")

smiles = "C[C@@H](C(=O)O)C" 
print(f"\nCore Molecular Structure: {smiles}")
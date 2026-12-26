import numpy as np
from brian2 import *

# Model: Efficiency of Photo-Quantum Bio-Filter (PQBF)
def simulate_efficiency(temp, conc):
    scattering = 0.05
    diffusion = 0.02
    eff = 0.98 - (scattering * (300/temp)) - (diffusion * np.log1p(conc))
    return max(0.0, min(0.94, eff))

data = []
temps = [280, 290, 300, 310, 320]
concs = [0.1, 0.5, 1.0, 5.0, 10.0]

print(f"{'Temp_K':<10} | {'Conc':<10} | {'Efficiency':<10}")
print("-" * 35)

for t in temps:
    for c in concs:
        e = simulate_efficiency(t, c)
        data.append((t, c, round(e, 4)))

for row in data[:6]:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10}")

# Chemical structure concept
smiles = "[Ti](=O)([O-])[O-]"
print(f"\nActive Site Core: {smiles}")

# Spiking Neuron simulation
# Using a simple scope to avoid initialization conflicts
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (1 - v)/tau : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neurons.v = 'rand()'
run(10*ms)
print("\nNeural Logic Controller: Operational")
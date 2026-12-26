import numpy as np
from brian2 import *

# Simulation of Homeostatic Spiking Neural Network (SNN)
# Using explicit namespace to avoid import conflicts
start_scope()
duration = 100 * ms
tau = 20 * ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
I : volt
v_rest : volt
'''

# Network setup
G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
G.v = -70 * mV
G.v_rest = -70 * mV
G.I = '20*mV * rand()'

# Monitoring
mon = StateMonitor(G, 'v', record=True)
run(duration)

# Efficiency Calculation (Manual table formatting)
efficiency_data = []
for i in range(6):
    input_p = 100.0 - (i * 2.5)
    loss = (i * 12.5) + 15.0
    eff = (input_p - loss) / input_p
    efficiency_data.append([i, input_p, loss, eff * 100])

header = f"{'Cycle':<8} | {'Input_W':<10} | {'Loss':<10} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))
for row in efficiency_data:
    print(f"{row[0]:<8} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<12.2f}")

# Molecular representation
smiles_rigid = "c1ccccc1"
smiles_hybrid = "CCOc1ccccc1"

print(f"\nRigid Structural Base: {smiles_rigid}")
print(f"Fluidic Hybrid State: {smiles_hybrid}")
import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Parameters: Degradation vs Regeneration
cycles = 100
degradation_rate = 0.05
regeneration_efficiency = 0.88 # < 95%

# Spiking neural network simulation
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = '0.5 + rand()*0.5'
run(10*ms)

# Energy Conservation Simulation
data = []
energy_stored = 1.0
for i in range(cycles):
    loss = energy_stored * degradation_rate
    recovered = loss * regeneration_efficiency
    energy_stored = (energy_stored - loss) + recovered
    if i % 20 == 0:
        data.append([i, energy_stored, loss, recovered, energy_stored])

# Print table
header = f"{'Cycle':<10} | {'Stability':<10} | {'Loss':<10} | {'Recovery':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# Molecular structure
smiles_design = "C[Si](C)(O[Si](C)(C)O)O[Si](C)(C)O[Si](C)(C)C" 
print(f"\nTarget Molecule SMILES: {smiles_design}")
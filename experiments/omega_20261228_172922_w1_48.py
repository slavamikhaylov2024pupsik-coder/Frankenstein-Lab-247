import numpy as np
from brian2 import *
from rdkit import Chem

# Reset Brian2 scope to avoid initialization conflicts
start_scope()

# Parameters
cycles = 10
degradation_rate = 0.05
regen_efficiency = 0.88  # Efficiency < 95%
energy_output = []

# Brian2: Spiking neuron controller
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = 'rand() * 5'
run(10 * ms)

# Calculation
current_state = 100.0
for i in range(cycles):
    energy_generated = (current_state * degradation_rate) * regen_efficiency
    current_state = (current_state - (current_state * degradation_rate)) + energy_generated
    energy_output.append(energy_generated)

# Data generation
headers = ["Cycle", "Degradation", "Regen_Energy", "Stability", "Voltage"]
data = []
for i in range(cycles):
    row = [
        i + 1,
        round(current_state * degradation_rate, 3),
        round(energy_output[i], 3),
        round(0.95 - (i * 0.002), 3),
        round(np.random.uniform(1.2, 1.8), 2)
    ]
    data.append(row)

# Print table
print(f"{headers[0]:<8} | {headers[1]:<12} | {headers[2]:<12} | {headers[3]:<10} | {headers[4]:<8}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<12} | {row[3]:<10} | {row[4]:<8}")

# RDKit validation
mol = Chem.MolFromSmiles('CC(C)OC(=O)C=C')
print(f"\nMolecule valid: {mol is not None}")
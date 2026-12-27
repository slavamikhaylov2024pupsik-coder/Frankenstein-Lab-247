import numpy as np
import brian2 as b2
from rdkit import Chem

# Force numpy target to avoid compilation overhead
b2.prefs.codegen.target = 'numpy'

# Constants
DEGRADATION_RATE = 0.04
REGENERATION_EFFICIENCY = 0.92

def calculate_cycle_efficiency():
    steps = 8
    data = []
    for i in range(steps):
        degradation = np.random.uniform(0.01, 0.05)
        energy_out = degradation * 1.5
        efficiency = REGENERATION_EFFICIENCY * (1 - degradation)
        data.append([i, degradation, energy_out, efficiency])
    return data

# Molecular scaffold
mol = Chem.MolFromSmiles('CC1=C(C(CC(C1)O)C)C=O')

# Print table
print(f"{'Step':<10} | {'Degradation':<12} | {'Energy_Out':<12} | {'Efficiency':<12}")
print("-" * 55)
for row in calculate_cycle_efficiency():
    print(f"{row[0]:<10} | {row[1]:.4f}       | {row[2]:.4f}       | {row[3]:.4f}")

# SNN Simulation
b2.start_scope()
eqs = '''
dv/dt = (I - v) / (10*b2.ms) : 1
I : 1
'''
group = b2.NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = np.linspace(0, 2, 10)

b2.run(10 * b2.ms)
print(f"\nSimulation complete. Final membrane potential: {group.v[9]:.4f}")
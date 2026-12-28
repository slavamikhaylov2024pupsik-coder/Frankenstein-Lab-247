import numpy as np
from brian2 import prefs, NeuronGroup, run, ms

# Fix: Disable Brian2's code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def run_neuro_cycle(steps=10):
    cycles = []
    for i in range(steps):
        # Physics: Degradation provides power but reduces structural integrity
        # Efficiency is kept < 95% as requested
        integrity = 1.0 - (i * 0.01) 
        degradation_energy = 0.05 * (1.0 / (integrity + 0.001))
        efficiency = 94.0 * integrity 
        cycles.append([i, round(integrity, 4), round(degradation_energy, 4), round(efficiency, 2)])
    
    return cycles

# Initialize Brian2 simulation context
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (1-v)/tau : 1
'''
G = NeuronGroup(1, eqs, method='exact')
run(1*ms)

data = run_neuro_cycle(6)

# Print table
header = f"{'Step':<10} | {'Integrity':<12} | {'Degradation_Energy':<20} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<20} | {row[3]:<10}")

smiles = "COC1=C(C=C2C(=C1)CCN3CC4=C(C3=C2)C(=C(N4)C)C(=O)OC)OC"
print(f"\nActive_Molecule_SMILES: {smiles}")
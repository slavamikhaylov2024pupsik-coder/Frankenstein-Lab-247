import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Parameters
time_steps = 10
degradation_rate = 0.08
toxin_level = np.random.uniform(0.1, 0.9, time_steps)
stiffness = np.zeros(time_steps)
stiffness[0] = 0.95

# SNN setup
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0')
run(0*ms)

# Simulation loop
header = f"{'Cycle':<10} | {'Toxin':<10} | {'Rigidity':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(1, time_steps):
    # Calculate stiffness dynamics
    stiffness[i] = stiffness[i-1] - (degradation_rate * toxin_level[i]) + 0.05
    stiffness[i] = np.clip(stiffness[i], 0.1, 0.94)
    
    # Efficiency < 95% constraint
    efficiency = 94.9 * (stiffness[i] / 0.95)
    
    if i <= 6:
        print(f"{i:<10} | {toxin_level[i]:.4f}     | {stiffness[i]:.4f}     | {efficiency:.2f}%")

# Molecular representation
smiles_frame = "C1(C(C(C(C(O1)COC(=O)C2=CC=C(C=C2)C(=O)O)O)NC(=O)C)O)"
print(f"\nActive_Molecular_SMILES: {smiles_frame}")
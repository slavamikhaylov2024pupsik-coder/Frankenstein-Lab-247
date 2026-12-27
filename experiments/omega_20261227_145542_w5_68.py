import numpy as np
from brian2 import prefs, NeuronGroup, ms, run

# Fix Brian2 environment preferences to prevent import/compilation errors
prefs.codegen.target = 'numpy'

n_neurons = 100
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0')
group.v = 'rand()'
group.I = 'rand()*2'
run(1*ms)

steps = 6
data = []
efficiency = 0.94

header = f"{'Cycle_ID':<10} | {'Efficiency':<12} | {'Load_N':<10} | {'Fluidity_Index':<15}"
print(header)
print("-" * len(header))

for i in range(steps):
    efficiency -= (0.01 + np.random.rand()*0.01)
    load_stress = 100 + i*15
    phase_transition_val = 0.85 + (i*0.01)
    
    row = f"{i:<10} | {round(efficiency, 4):<12} | {load_stress:<10} | {round(phase_transition_val, 3):<15}"
    print(row)

smiles = "C1=CC=C(C=C1)NC(=O)O[Ga]OC(=O)NC2=CC=CC=C2"
print(f"\nPolymer_Interface_SMILES: {smiles}")
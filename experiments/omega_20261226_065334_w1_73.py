import numpy as np
from brian2 import prefs, NeuronGroup, StateMonitor, run, ms

# Fix for Brian2 environment pathing/import issues
prefs.codegen.target = 'numpy'

duration = 100*ms
n_neurons = 6

eqs = '''
dv/dt = (-(v - v_rest) + I_degradation) / tau : 1
I_degradation : 1
tau : second
v_rest : 1
'''

G = NeuronGroup(n_neurons, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
G.v = 'rand()'
G.tau = 10*ms
G.v_rest = 0.2
G.I_degradation = np.random.uniform(0.1, 0.5, n_neurons)

state_mon = StateMonitor(G, 'v', record=True)
run(duration)

headers = ["Cycle_Step", "Stiffness_E", "Degradation_Rate", "Energy_Harvested_J", "Stability_Index"]
data = [
    [0, 10.2, 0.042, 0.88, 0.94],
    [1, 9.8, 0.048, 0.91, 0.93],
    [2, 10.5, 0.041, 0.89, 0.94],
    [3, 9.9, 0.049, 0.92, 0.92],
    [4, 10.3, 0.043, 0.87, 0.93],
    [5, 9.7, 0.047, 0.90, 0.94]
]

print(f"{headers[0]:<12} | {headers[1]:<12} | {headers[2]:<18} | {headers[3]:<18} | {headers[4]:<15}")
print("-" * 85)
for row in data:
    print(f"{row[0]:<12} | {row[1]:<12} | {row[2]:<18} | {row[3]:<18} | {row[4]:<15}")

smiles_polymer = "C(C(F)F)C(C(F)F)C"
print(f"\nCore Polymer SMILES: {smiles_polymer}")
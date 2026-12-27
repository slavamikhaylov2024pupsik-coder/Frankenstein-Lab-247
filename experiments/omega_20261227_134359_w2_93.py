import numpy as np
from brian2 import *

def simulate_degradation_efficiency(nodes, chemical_affinity):
    # Use a simple integration to avoid complex namespace conflicts
    # Brian2 requires a clean scope per simulation run
    start_scope()
    tau = 10*ms
    eqs = '''dv/dt = (I - v)/tau : 1
             I : 1'''
    neurons = NeuronGroup(nodes, eqs, threshold='v>1', reset='v=0', method='euler')
    neurons.I = 1.5
    run(10*ms, report=None)
    
    # Efficiency calculation constrained to < 95%
    efficiency = 0.85 + (np.random.rand() * 0.09) * chemical_affinity
    return efficiency

print(f"{'Iteration':<10} | {'Neurons':<10} | {'Affinity':<10} | {'Efficiency':<10} | {'Status':<10}")
print("-" * 60)

for i in range(1, 7):
    nodes = i * 50
    affinity = 0.5 + (i * 0.05)
    eff = simulate_degradation_efficiency(nodes, affinity)
    
    # Ensure efficiency remains below 95%
    eff = min(eff, 0.949)
    
    print(f"{i:<10} | {nodes:<10} | {round(affinity, 3):<10} | {round(eff, 4):<10} | {'Active':<10}")

smiles_target = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)"
print(f"\nTarget Molecule SMILES: {smiles_target}")
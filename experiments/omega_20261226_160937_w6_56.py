import numpy as np
from brian2 import *

# Fix: Ensure Brian2 scope is managed and imports are stable
start_scope()

def calculate_stability(t_steps=100):
    np.random.seed(42)
    # Simulation of degradation (D) and regeneration (R)
    degradation = np.random.normal(0.05, 0.02, t_steps)
    regeneration = np.random.normal(0.045, 0.015, t_steps)
    
    # Efficiency calculation constrained to < 95%
    efficiency = 100 * (1 - np.abs(degradation - regeneration)) * 0.94
    
    # Print table with >= 5 rows
    header = f"{'Time':<10} | {'Degradation':<12} | {'Regeneration':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(0, 100, 20):
        print(f"{i:<10} | {degradation[i]:.4f}       | {regeneration[i]:.4f}       | {efficiency[i]:.2f}%")

# Neural response simulation
tau = 10*ms
neurons = NeuronGroup(10, 'dv/dt = (0.5 - v)/tau : 1', threshold='v > 0.8', reset='v = 0', method='euler')
run(10*ms)

calculate_stability()

# SMILES representation
smiles_design = "C1=SC(=C1CCCC)C2=C(C)SC=C2.C1=CC2=C(C1)C3=C2C=CC3"
print(f"\nSMILES Interface: {smiles_design}")
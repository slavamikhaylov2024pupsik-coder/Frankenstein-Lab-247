import numpy as np
from brian2 import *

# Parameters for the metabolic-glass feedback loop
n_neurons = 100
tau = 10*ms
v_rest = -70*mV
v_thresh = -50*mV

# Simulation of the degradation-to-energy cycle
time_steps = 6

def get_entropy_loss(degradation_rate):
    # Physics approximation: Energy conversion efficiency drops with higher degradation
    return 0.06 + (0.1 * np.log(degradation_rate + 1))

# Header for the table
print(f"{'Iteration':<10} | {'Degradation':<12} | {'Efficiency':<10} | {'Stability':<10} | {'Power (mW)':<10}")
print("-" * 65)

for i in range(time_steps):
    degradation_input = np.random.uniform(0.5, 2.0)
    efficiency = 1.0 - get_entropy_loss(degradation_input)
    
    # Ensure efficiency < 95% as per constraints
    if efficiency >= 0.95:
        efficiency = 0.94
    
    stability = 1.0 / (1.0 + degradation_input)
    power_output = degradation_input * efficiency * 100
    
    print(f"{i+1:<10} | {round(degradation_input, 3):<12} | {round(efficiency, 3):<10} | {round(stability, 3):<10} | {round(power_output, 2):<10}")

# Chemical identity of the active catalytic site (SMILES)
smiles_catalyst = "C1=CC=C(C=C1)C(C)(C)OC(=O)C" 
print(f"\nCatalytic Scaffold SMILES: {smiles_catalyst}")
import numpy as np
from brian2 import *

# Simulation of the Spiking Feedback Loop for Entropic-Actuator
# Entropy-driven stiffening: V_m decreases as degradation (I_d) increases
def simulate_actuator_loop():
    # Parameters
    time_steps = 100
    degradation_rate = 0.04
    eff_base = 0.92
    
    # Header for the table
    print(f"{'Step':<10} | {'Degradation':<12} | {'Rigidity':<10} | {'Efficiency':<10}")
    print("-" * 55)
    
    data = []
    for t in range(time_steps):
        # Physical contradiction: degradation (d) powers rigidity (s)
        d = 1 - np.exp(-degradation_rate * t)
        s = 1.0 - (d * 0.5) # Rigidity scales inversely with decay
        efficiency = eff_base * (1 - (d * 0.05)) # System efficiency
        
        # Store and print every 20th row
        if t % 20 == 0:
            print(f"{t:<10} | {round(d, 4):<12} | {round(s, 4):<10} | {round(efficiency, 4):<10}")
            data.append([t, round(d, 4), round(s, 4), round(efficiency, 4)])
    
    return data

results = simulate_actuator_loop()

# Chemical structure concept (SMILES for a cross-linked extremist-derived polymer)
# Represents the rigid-fluid backbone
smiles = "C1(C(=O)O)CC(C(=O)O)C1" 
print(f"\nCore Polymer SMILES: {smiles}")
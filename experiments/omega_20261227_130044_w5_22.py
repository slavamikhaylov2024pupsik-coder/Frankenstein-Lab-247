import numpy as np
from brian2 import ms, mV

# Parameters for Spiking Neural Control of Membrane Pore State
tau = 10*ms
v_reset = -70*mV
v_threshold = -50*mV

# Simulation of 6 cycles of Membrane State (Pore opening/cleaning)
input_stress = np.array([0.1, 0.8, 0.15, 0.9, 0.2, 0.75]) 

def simulate_membrane_control(stress_inputs):
    results = []
    v = -70*mV
    for i, s in enumerate(stress_inputs):
        # Spike logic: High stress triggers a 'clean' pulse
        if s > 0.5:
            state = "CLEANING"
            v = v_reset
        else:
            state = "EVAPORATION"
            v += (s * 20)*mV
            
        # Efficiency constrained < 95% due to entropy/clogging
        efficiency = 94.0 - (i * 0.5) + (np.random.normal(0, 0.1))
        results.append((i+1, s, state, round(efficiency, 2)))
    return results

data = simulate_membrane_control(input_stress)

# Print table using standard formatting
print(f"{'Cycle':<8} | {'Stress':<8} | {'State':<12} | {'Efficiency_%':<12}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<8} | {row[2]:<12} | {row[3]:<12}")

# SMILES representation of the functional hydrogel matrix base
smiles_core = "C=CC(=O)NCC(=O)C=C" 
print(f"\nCore Molecular Interface (SMILES): {smiles_core}")
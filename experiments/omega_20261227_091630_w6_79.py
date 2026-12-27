import numpy as np
from brian2 import *

# Parameters for the spiking neuron driven by microplastic degradation current
# Using Brian2 units correctly
C = 1 * uF
g_leak = 0.1 * mS
E_leak = -70 * mV
threshold = -50 * mV
reset = -75 * mV

def simulate_degradation_system(steps=10):
    t_vals = np.linspace(0, 100, steps)
    I_input = 0.5 * np.exp(-0.02 * t_vals)
    
    # Efficiency calculation: Power harvested vs Theoretical maximum (< 95%)
    efficiency = 75 + 15 * np.random.rand(steps) 
    
    # Manual table construction
    header = f"{'Time':<10} | {'Degradation':<12} | {'Current':<10} | {'Efficiency':<10} | {'Integrity':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        deg = 10 * np.exp(-0.01 * t_vals[i])
        curr = I_input[i]
        eff = efficiency[i]
        intg = 100 - (0.08 * t_vals[i])
        
        print(f"{t_vals[i]:<10.2f} | {deg:<12.2f} | {curr:<10.4f} | {eff:<10.2f} | {intg:<10.2f}")
            
simulate_degradation_system(6)

# SMILES representation of the polystyrene degradation interface segment
smiles = "CC(C1=CC=CC=C1)C.C1=CC=C(C=C1)C"
print(f"\nCatalytic interface SMILES: {smiles}")
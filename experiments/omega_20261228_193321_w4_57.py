import numpy as np
from brian2 import *

def simulate_csss_efficiency():
    n_neurons = 100
    tau = 10*ms
    v_const = 0.85 
    chirality_index = np.linspace(0.1, 0.9, 6)
    
    efficiency_data = []
    
    for q in chirality_index:
        eff = 100 * (1 - (v_const * q**2))
        if eff >= 0:
            efficiency_data.append((q, eff))
        else:
            efficiency_data.append((q, 0.0))
            
    print(f"{'Chirality':<15} | {'Efficiency (%)':<15}")
    print("-" * 35)
    for q, eff in efficiency_data:
        print(f"{q:<15.2f} | {eff:<15.2f}")

simulate_csss_efficiency()
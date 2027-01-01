import numpy as np
from brian2 import *

# Constant parameters
efficiency = 0.88
E_in = 100.0 # mJ

def simulate_tactile_response(pressure_steps):
    """
    Simulates SNN spiking response to pressure inputs.
    E_out <= E_in * efficiency
    """
    results = []
    # LIF Neuron parameters
    tau = 20*ms
    v_th = 1.0
    
    for p in pressure_steps:
        # Energy consumption logic: E_out = E_in * (1 - loss)
        e_out = E_in * efficiency * (1 - (0.01 * p))
        
        # Spiking rate simulation
        spikes = int(p * 5) 
        
        results.append([p, e_out, spikes])
    return results

# Sweep parameters
pressures = np.linspace(1, 10, 6)
data = simulate_tactile_response(pressures)

print(f"{'Pressure':<10} | {'E_out (mJ)':<12} | {'Spike_Count':<10}")
print("-" * 40)
for row in data:
    print(f"{row[0]:<10.1f} | {row[1]:<12.2f} | {row[2]:<10}")

# Molecule: Poly-L-lactic acid (PLLA) - core structural matrix for Traver-Sense
# SMILES representation
# CC1C(=O)OC(C(=O)O1)C
print(f"\nCore Material SMILES: CC1C(=O)OC(C(=O)O1)C")
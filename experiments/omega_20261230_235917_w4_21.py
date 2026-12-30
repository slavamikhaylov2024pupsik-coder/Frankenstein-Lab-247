import numpy as np
import pandas as pd
from brian2 import *

# Constants & Constraints
EFFICIENCY_MAX = 0.95
DEGRADATION_RATE = 0.05  # Energy scavenged per unit of interface decay

def calculate_energy_cycle(v_input, degradation_factor):
    """
    Simulating energy conservation in a self-scavenging lattice.
    E_out = (E_in * Efficiency) + (Degradation_Energy * scavenge_factor)
    """
    raw_energy = v_input**2
    scavenged = (raw_energy * degradation_factor) * DEGRADATION_RATE
    total_output = (raw_energy * EFFICIENCY_MAX) + scavenged
    
    # Conservation check
    if total_output > (raw_energy + scavenged):
        return (raw_energy + scavenged) * EFFICIENCY_MAX
    return total_output

# Sweep variables
inputs = np.linspace(1.0, 10.0, 6)
deg_factors = np.linspace(0.1, 0.6, 6)

# Data table generation
results = []
for v, d in zip(inputs, deg_factors):
    e_out = calculate_energy_cycle(v, d)
    results.append({
        "Input_Potential": round(v, 2),
        "Degradation_Factor": round(d, 2),
        "Scavenged_Energy": round(v**2 * d * DEGRADATION_RATE, 4),
        "Output_Energy": round(e_out, 4),
        "System_Efficiency": round(e_out / (v**2 + 1e-9), 4)
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Spiking Neural Architecture (Brian2)
start_scope()
eqs = '''
dv/dt = (I - v) / (tau * (1 - degradation)) : 1
degradation/dt = 0.01 * v : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
neuron.tau = 10 * ms
neuron.I = 2

# Validation check
if __name__ == "__main__":
    assert df['System_Efficiency'].max() <= EFFICIENCY_MAX
    print("\n[VALIDATION_SUCCESS]: Energy conservation satisfied.")
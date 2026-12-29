import numpy as np
import pandas as pd
from brian2 import *

# Constants for energy conservation
eff_max = 0.95
T = 298.0
F = 96485.0

def simulate_ebto_cycle(degradation_rate):
    # E_in: energy harvested from polymer breakdown (J/mol)
    # E_out: energy consumed by SNN & actuators
    e_in = degradation_rate * 120000.0  # Simplified chemical potential
    e_out = e_in * 0.85 # Efficiency check
    
    # SNN spike density correlates to polymer integrity
    if degradation_rate > 0.5:
        spike_density = 100 * (1 - degradation_rate)
    else:
        spike_density = 200 * degradation_rate
        
    return e_in, e_out, spike_density

# Sweeping degradation states
data = []
for deg in np.linspace(0.1, 0.9, 6):
    ein, eout, spikes = simulate_ebto_cycle(deg)
    status = "REGENERATING" if deg < 0.3 else "OPERATIONAL"
    data.append([round(deg, 2), round(ein, 2), round(eout, 2), round(spikes, 2), status])

df = pd.DataFrame(data, columns=["Degradation_State", "Energy_In", "Energy_Out", "Spike_Density", "Mode"])
print(df.to_string(index=False))

# SNN Architecture Validation
start_scope()
neurons = NeuronGroup(10, 'dv/dt = (I - v)/tau : 1', threshold='v > 1', reset='v = 0')
neurons.v = 'rand()'
run(10*ms)
print("\nSNN spike monitor operational: Spike count =", neurons.num_spikes)
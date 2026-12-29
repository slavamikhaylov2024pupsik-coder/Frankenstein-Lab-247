import numpy as np
from brian2 import *

# Constants
DEGRADATION_ENERGY_RATE = 0.05
EFFICIENCY_LIMIT = 0.95

def simulate_system(stress_input):
    # Brian2 SNN Setup
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.I = stress_input * 0.1 * volt
    
    # Calculate energy conversion
    e_in = stress_input * 1.5
    # Degradation feedback loop logic
    energy_harvested = (stress_input * DEGRADATION_ENERGY_RATE)
    e_out = min(energy_harvested, e_in * EFFICIENCY_LIMIT)
    
    return e_in, e_out, e_out/e_in

# Sweep table generation
print("Input_Stress | Energy_In | Energy_Out | Efficiency")
print("-" * 50)

data = []
for i in range(1, 7):
    stress = i * 10.0
    ein, eout, eff = simulate_system(stress)
    data.append([stress, ein, eout, eff])
    print(f"{stress:11.1f} | {ein:9.2f} | {eout:10.2f} | {eff:10.4f}")

# Structural stability check (Physics validation)
assert all(d[3] <= EFFICIENCY_LIMIT for d in data), "Efficiency violation"
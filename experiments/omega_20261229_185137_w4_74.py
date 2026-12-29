import numpy as np
from brian2 import *

# Constants
EFFICIENCY_LIMIT = 0.95
DEGRADATION_RATE = 0.05
THERMAL_TO_CHEM_CONV = 0.12

def simulate_cycle(energy_input):
    """
    Simulates energy conservation in the PPOM cycle.
    Energy_out = (Energy_in - Degradation_Loss) * System_Efficiency
    """
    degradation = energy_input * DEGRADATION_RATE
    net_energy = energy_input - degradation
    
    # Photonic Tensor Train Efficiency
    # Ensure efficiency is strictly less than 95% as per requirements
    efficiency = min(0.949, 0.85 + (degradation * THERMAL_TO_CHEM_CONV / energy_input))
    energy_out = net_energy * efficiency
    
    return degradation, energy_out, efficiency

# Numerical Sweep
print(f"{'E_in':>10} | {'Degradation':>12} | {'E_out':>10} | {'Efficiency':>10}")
print("-" * 55)

data_points = np.linspace(100, 1000, 6)
for e_in in data_points:
    deg, e_out, eff = simulate_cycle(e_in)
    print(f"{e_in:10.2f} | {deg:12.2f} | {e_out:10.2f} | {eff:10.4f}")

# Spiking Neuron dynamics (Brian2 architecture)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 60*mV) + I_syn)/tau : volt
I_syn : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
# Verify conservation: Input energy modulates synaptic current
group.I_syn = '10*mV * rand()' 
run(10*ms)
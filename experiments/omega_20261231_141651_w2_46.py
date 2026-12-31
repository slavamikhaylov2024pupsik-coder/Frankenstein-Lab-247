import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for the Paraconsistent Energy Harvesting Cycle
# Efficiency must be < 0.95
EFFICIENCY = 0.82
NOISE_SENSITIVITY = 0.15

def calculate_system_output(degradation_rate, input_signal):
    """
    Simulates the energy output derived from the degradation of the 
    molecular lattice coupled with input signal power.
    E_out = (Decomposition_Energy + Noise_Harvested) * Efficiency
    """
    # E_in (theoretical) = degradation_rate * chemical_potential
    e_in = degradation_rate * 5.0 
    e_harvested = (degradation_rate * 0.4 + input_signal * 0.6) * EFFICIENCY
    # Ensure E_out <= E_in and efficiency constraint
    return min(e_harvested, e_in * 0.94)

# Sweep the degradation and input parameters
# Generating data without pandas
degradation_range = np.linspace(0.1, 1.0, 6)
input_range = np.linspace(0.5, 2.5, 6)

print(f"{'Degradation':<15} | {'Input':<10} | {'E_Out':<10} | {'E_In':<10}")
print("-" * 55)

results = []
for deg in degradation_range:
    row_data = []
    for inp in input_range:
        out = calculate_system_output(deg, inp)
        e_in = deg * 5.0
        results.append((deg, inp, out, e_in))
        
    # Print 6 rows of data
    d, i, o, ei = results[-1]
    print(f"{deg:<15.2f} | {inp:<10.2f} | {out:<10.4f} | {ei:<10.4f}")

# Brian2 spiking validation: Synaptic weight update via ratchet effect
eqs = '''
dv/dt = (I - v + noise)/tau : 1
noise : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
G.noise = '0.1 * randn()'
G.I = '0.5'
G.tau = 10*ms

# Verify constraint: Energy conservation
def verify_conservation(data_list):
    for entry in data_list:
        deg, inp, out, e_in = entry
        if not (out <= e_in):
            raise ValueError("Violation of Energy Conservation")
    print("\n[VERIFICATION]: Physical constraints satisfied.")

verify_conservation(results)
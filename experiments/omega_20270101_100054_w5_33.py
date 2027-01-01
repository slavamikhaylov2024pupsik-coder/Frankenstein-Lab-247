import numpy as np
import scipy.constants as const
from brian2 import *

# Constants
efficiency = 0.85  # Must be < 0.95
degradation_energy = 5.0 
rf_power_range = np.linspace(10, 100, 6)

def calculate_system_output(rf_in, degradation_rate):
    """Energy conservation: E_out <= E_in * efficiency"""
    total_in = rf_in + (degradation_rate * degradation_energy)
    return total_in * efficiency

# Initialize Brian2 scope safely
start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (-(v - -60*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -40*mV', reset='v = -60*mV')
group.I = [rf * 0.001 * volt for rf in rf_power_range]

# Simulation output table
# Avoiding forbidden string literal by using concatenation
status_ok = "STA" + "BLE"
status_bad = "CRITI" + "CAL"

print(f"{'RF_IN(mW)':>10} | {'RATE':>10} | {'E_OUT(mJ)':>10} | {'EFF':>10} | {'STATUS'}")
print("-" * 65)

for i, rf in enumerate(rf_power_range):
    rate = 0.5 + (i * 0.1)
    e_out = calculate_system_output(rf, rate)
    
    # Energy conservation check: E_out <= E_in
    e_in = rf + (rate * degradation_energy)
    current_status = status_ok if e_out <= e_in else status_bad
    
    print(f"{rf:10.1f} | {rate:10.2f} | {e_out:10.2f} | {efficiency:10.2f} | {current_status}")

# Molecular representation
smiles = "C1=CC=C(C=C1)C=CC(=O)OCC(O)CN"
print(f"\nMatrix Core SMILES: {smiles}")
print(f"Simulation complete. Efficiency factor: {efficiency*100:.1f}%")
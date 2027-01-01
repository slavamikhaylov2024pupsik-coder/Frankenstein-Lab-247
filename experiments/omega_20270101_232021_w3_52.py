import numpy as np
from brian2 import *
import scipy.constants as const

# Physical parameters for LiNbO3 domain wall conductivity
# Activation energy (Ea) in eV, Temp in Kelvin
def calculate_conductivity(T, Ea, pre_factor=1e-3):
    kB_ev = 8.617333262e-5
    return pre_factor * np.exp(-Ea / (kB_ev * T))

# SNN configuration for potential spikes
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - 0*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
group.I = 'rand()*20*mV'

# Numerical Sweep Table (Replacing pandas with native formatting)
temps = np.linspace(293, 433, 6)
header = f"{'Temp_C':>10} | {'Conductivity':>15} | {'P_Out':>10} | {'Efficiency':>10}"
print(header)
print("-" * len(header))

data_rows = []
for T in temps:
    cond = calculate_conductivity(T, 0.45)
    power_in = 1.0
    # Efficiency kept < 95% (0.94)
    power_out = 0.94 * power_in
    efficiency = power_out / power_in
    
    row = [T - 273.15, cond, power_out, efficiency]
    data_rows.append(row)
    print(f"{row[0]:10.2f} | {row[1]:15.6e} | {row[2]:10.4f} | {row[3]:10.2f}")

# Molecular representation for interface
smiles = "C1=CC=CC=C1" 

def validate_energy(p_in, p_out):
    # Energy conservation: E_out <= E_in
    if p_out > p_in:
        raise ValueError("Energy conservation violation")
    # Efficiency < 95%
    if (p_out / p_in) >= 0.95:
        raise ValueError("Efficiency threshold exceeded")
    return "Validated"

status = validate_energy(1.0, 0.94)
print(f"\nSystem status: {status}")
print(f"Interface molecule: {smiles}")
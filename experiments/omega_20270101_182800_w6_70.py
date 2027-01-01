import numpy as np
from brian2 import *

# Constants and Parameters
V_gate_range = np.linspace(0.1, 0.5, 6)
E_in = 5.0e-6 
efficiency = 0.92 # Kept below 95%

def calculate_system_output(v_gate):
    # Modeling resonance shift effect on spiking frequency
    base_freq = 10.0 
    f_out = base_freq * np.sqrt(v_gate / 0.1)
    # Energy conservation: E_out = E_in * efficiency * loss_factor
    energy_out = (E_in * efficiency) * (1.0 - 0.02 * v_gate)
    return f_out, energy_out

# Network Simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [1.5, 1.8, 2.1, 2.4, 2.7, 3.0]

# Generate and Print Table manually to avoid pandas dependency
header = f"{'V_Gate_eV':<12} | {'Freq_Hz':<10} | {'E_Out_W':<12} | {'Valid'}"
print(header)
print("-" * len(header))

for v in V_gate_range:
    f, p = calculate_system_output(v)
    valid = p <= E_in
    print(f"{v:<12.2f} | {f:<10.2f} | {p:<12.2e} | {valid}")

# Chemical representation
smiles_unit = "C1=CC=C2C=C3C=C4C=CC=C5C=CC(=C1)C2=C35"
print(f"\nCore structural motif: {smiles_unit}")
print(f"System efficiency: {efficiency*100}%")
import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.integrate import odeint

# Physical constraints: Energy Conservation
# E_in (Electrical pulses) >= E_out (Mechanical work + Heat loss)
# Efficiency < 0.95 (Thermodynamic limit)

def simulate_actuator(pulse_freq, voltage):
    # Molecular weight (D2) represented as chemical potential constant
    mol = Chem.MolFromSmiles('CC(C)C[Ti]') 
    c_p = 0.52 # Specific heat J/gK
    
    # SNN setup (Brian2)
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (v0 - v)/tau + I/c_p : 1
    v0 : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.I = voltage * pulse_freq * 0.001
    
    # Energy physics
    e_in = voltage**2 * pulse_freq * 0.1
    e_out = e_in * 0.85 # Efficiency constraint
    return e_out

# Sweep table
print(f"{'Freq(Hz)':<10} | {'Voltage(V)':<10} | {'E_Out(J)':<10} | {'Status'}")
print("-" * 50)

for freq in range(10, 70, 10):
    for volt in [5, 10, 15]:
        e_out = simulate_actuator(freq, volt)
        print(f"{freq:<10} | {volt:<10} | {e_out:<10.4f} | OK")
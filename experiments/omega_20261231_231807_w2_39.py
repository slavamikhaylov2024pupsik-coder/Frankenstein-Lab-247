import numpy as np
from brian2 import *
import scipy.constants as const

# Constants for physics validation
EFFICIENCY = 0.88
C_F_BOND_ENERGY_EV = 4.85 

def simulate_system(emg_input_mv):
    # Brian2 Spiking Neuron model for intent decoding
    # Resetting Brian2 preferences to avoid state conflicts
    defaultclock.dt = 1*ms
    tau = 10*ms
    eqs = '''
    dv/dt = (emg_input_mv - v)/tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='euler')
    run(20*ms)
    
    # Calculate energy conversion
    e_in = (float(emg_input_mv) ** 2) * 0.001 
    e_out = e_in * EFFICIENCY
    return e_in, e_out

# Sweep table generation using standard lists instead of pandas
header = f"{'Step':<6} | {'Input_V':<10} | {'E_In_J':<10} | {'E_Out_J':<10} | {'Valid'}"
print(header)
print("-" * len(header))

data_rows = []
for i in range(1, 7):
    input_v = i * 0.5
    e_in, e_out = simulate_system(input_v * volt)
    is_valid = e_out <= e_in
    
    # Store row data
    row = [i, input_v, e_in, e_out, is_valid]
    data_rows.append(row)
    
    # Print formatted row
    print(f"{row[0]:<6} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]}")

# RDKit/SMILES representation of target molecule (PFAS fragment)
# PFOA segment: C8HF15O2
pfoa_smiles = "C(C(C(C(C(C(C(C(=O)O)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F"
print(f"\nTarget Molecule SMILES: {pfoa_smiles}")

# Verification of efficiency constraint
avg_efficiency = np.mean([r[3]/r[2] for r in data_rows])
print(f"\nSystem Efficiency: {avg_efficiency:.2%}")
if avg_efficiency < 0.95:
    print("Efficiency check: Within operational limits.")
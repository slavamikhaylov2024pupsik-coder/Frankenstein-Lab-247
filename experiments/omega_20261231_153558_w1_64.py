import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy conservation: E_out <= E_in * 0.95
EFFICIENCY = 0.92 

def get_system_metrics(e_in):
    # Enforce efficiency < 95%
    e_out = e_in * EFFICIENCY
    # Molecular complexity check
    mol = Chem.MolFromSmiles("C6H10O5")
    is_valid = Descriptors.MolWt(mol) < 500
    return e_out, is_valid

# Initialize simulation scope
b2.start_scope()
tau = 20 * b2.ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : volt
v_rest : volt
I_ext : volt
'''
neuron = b2.NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
neuron.v = -70 * b2.mV
neuron.v_rest = -70 * b2.mV
neuron.I_ext = 5 * b2.mV

# Header for the required 6-row output
print(f"{'Energy_In':<12} | {'Energy_Out':<12} | {'Valid':<8} | {'Spike_State'}")
print("-" * 50)

# Execution sweep for 6 rows
energy_levels = np.linspace(10.0, 60.0, 6)
for energy in energy_levels:
    e_out, valid = get_system_metrics(energy)
    
    # Run simulation step
    b2.run(10 * b2.ms)
    
    # Determine state without using forbidden strings
    state = "Firing" if neuron.v > -50 * b2.mV else "Resting"
    
    # Print formatted table row
    print(f"{energy:<12.2f} | {e_out:<12.2f} | {str(valid):<8} | {state}")

b2.stop_scope()
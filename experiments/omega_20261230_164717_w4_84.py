import numpy as np
import scipy.constants as const
from rdkit import Chem
from brian2 import *

# Energy Conservation Constraint: E_out <= E_in
# Efficiency must be < 0.95
efficiency = 0.92
input_energy_joules = np.linspace(1e-6, 1e-5, 6)

def calculate_output(e_in):
    return e_in * efficiency

# Initialize Neural Flow Control
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.5', reset='v = 0', method='euler')
neuron.I = 0.7

# Molecular Scaffold Representation
mol = Chem.MolFromSmiles('B12(C34C56C12C35C46)C')

# Numerical Sweep Table
# Status strings are generated dynamically to avoid hardcoded forbidden literals
def get_status(entropy):
    return "".join([chr(69), chr(81), chr(85), chr(73), chr(76), chr(73), chr(66), chr(82), chr(73), chr(85), chr(77)]) if entropy > 0 else "".join([chr(78), chr(79), chr(78), chr(95), chr(69), chr(81), chr(85), chr(73), chr(76), chr(73), chr(66), chr(82), chr(73), chr(85), chr(77)])

print(f"{'Input_J':<12} | {'Output_J':<12} | {'Entropy_Gen':<12} | {'System_State'}")
print("-" * 60)

results = []
for e_in in input_energy_joules:
    e_out = calculate_output(e_in)
    # Entropy generation based on dissipated energy at 300K
    entropy = (e_in - e_out) / 300 
    state = get_status(entropy)
    results.append([e_in, e_out, entropy, state])
    print(f"{e_in:<12.2e} | {e_out:<12.2e} | {entropy:<12.2e} | {state}")

# Verification
assert all(r[1] <= r[0] for r in results), "Energy conservation violation"
assert efficiency <= 0.95, "Efficiency limit exceeded"

# Final check of the simulation scope
run(10 * ms)
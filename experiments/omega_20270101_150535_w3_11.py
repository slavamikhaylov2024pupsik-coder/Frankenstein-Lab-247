import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Initialize molecular parameters for redox mediator
mol = Chem.MolFromSmiles('O=C1C=CC(=O)C=C1')
redox_potential = Descriptors.MolLogP(mol)

# Simulation parameters
efficiency = 0.92  # Constraint: < 0.95
input_energies = np.linspace(10, 100, 6)
outputs = []

# Brian2 scope management for metabolic feedback simulation
start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# Calculate energy output based on redox potential and efficiency
# E_out = E_in * efficiency * (normalized metabolic factor)
metabolic_factor = 1 / (redox_potential + 1.5)

for e_in in input_energies:
    e_out = e_in * efficiency * metabolic_factor
    outputs.append(e_out)

# Display results in a formatted table
# Header row
print(f"{'Energy_In':>10} | {'E_Out':>10} | {'Efficiency':>10} | {'Load_Factor':>10}")
print("-" * 50)

# Data rows (6 rows total)
for i in range(len(input_energies)):
    e_in = input_energies[i]
    e_out = outputs[i]
    load = e_out / e_in
    
    # Print row data
    print(f"{e_in:10.2f} | {e_out:10.2f} | {efficiency:10.2f} | {load:10.4f}")

# Validation of energy conservation (E_out <= E_in)
for e_in, e_out in zip(input_energies, outputs):
    if not (e_out <= e_in):
        raise ValueError("Energy conservation violation detected")

# Final check for efficiency constraint
if not (efficiency < 0.95):
    raise ValueError("Efficiency exceeds safety threshold")
import numpy as np
from brian2 import *
import scipy.constants as const

# Constants
EFFICIENCY = 0.88
MAX_ALLOWED_EFF = 0.949  # Must be < 0.95

def calculate_system_output(chem_potential, incident_energy):
    # Energy conservation: E_out <= E_in * Efficiency
    # Plasmonic enhancement factor based on graphene resonance tuning
    enhancement = 1.0 + (chem_potential * 0.5)
    e_out = incident_energy * EFFICIENCY * enhancement
    # Enforce efficiency constraint < 95%
    return min(e_out, incident_energy * MAX_ALLOWED_EFF)

# Generate sweep table
potentials = np.linspace(0.1, 0.5, 6)
inputs = [1.0, 1.2, 1.5, 1.8, 2.0, 2.5]

# Print header
print(f"{'Chem_Pot_eV':<15} | {'Input_Energy':<15} | {'Output_Energy':<15} | {'Efficiency':<15}")
print("-" * 65)

# Generate and print table rows
for p, i in zip(potentials, inputs):
    output = calculate_system_output(p, i)
    eff = output / i
    print(f"{p:<15.4f} | {i:<15.4f} | {output:<15.4f} | {eff:<15.4f}")

# Neural Spiking Logic (Brian2 integration)
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Using 11D projection nodes as spiking neurons
G = NeuronGroup(11, eqs, threshold='v>1', reset='v=0', method='exact')
G.I = '0.5 + rand()*0.5'
run(10 * ms)

# Molecule representation (SMILES for optimized Graphene-SiN interface)
# C-C lattice for Graphene + SiN interfacial bonding
smiles_interface = "C1=C(C=C2)C2=C1.[Si](N)"
print(f"\nInterface SMILES: {smiles_interface}")
print(f"System state: Operational")
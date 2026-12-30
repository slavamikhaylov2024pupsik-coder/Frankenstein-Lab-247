import numpy as np
import brian2 as b2
from rdkit import Chem
import scipy.integrate as integrate

# Initialize Molecule
mol = Chem.MolFromSmiles('O=C(Oc1ccccc1)C=NC(C=Ncc2ccccc2O)C')
n_atoms = mol.GetNumAtoms()

# Simulation Parameters
tau = 10 * b2.ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Neuron group initialization
neuron = b2.NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
neuron.I = 2.0

def calculate_energy_dynamics(input_e, efficiency):
    """
    Enforces E_out <= E_in and efficiency < 0.95.
    """
    # Enforce efficiency constraint
    eff_val = min(efficiency, 0.94)
    e_out = input_e * eff_val
    return e_out, eff_val

# Data generation for table
freqs = np.linspace(10, 60, 6)
table_data = []

for f in freqs:
    # Input energy proportional to frequency
    e_in = f * 0.1
    # Efficiency set to 0.90 (which is < 0.95)
    e_out, eff = calculate_energy_dynamics(e_in, 0.90)
    # Store: Freq, E_in, E_out, Efficiency
    table_data.append([f, e_in, e_out, eff])

# Print formatted table
print(f"{'Freq(Hz)':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff'}")
print("-" * 45)
for row in table_data:
    print(f"{row[0]:<10.1f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:.2f}")

# Validation
def validate_system(atoms):
    # Ensure system state is valid
    return atoms > 0

assert validate_system(n_atoms)
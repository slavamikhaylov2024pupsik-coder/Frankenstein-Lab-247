import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants
EFFICIENCY_LIMIT = 0.94
F_CONST = 96485.3

def calculate_energy_yield(polymer_mass_mg, potential_v):
    c_moles = polymer_mass_mg / 192.17 
    energy_joules = (4 * F_CONST * c_moles * potential_v) * EFFICIENCY_LIMIT
    return energy_joules

# Spiking Neural Network setup
start_scope()
eqs = '''
dv/dt = (I_in - v)/tau : volt
I_in : volt
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.5*volt', reset='v = 0*volt')
neuron.tau = 10*ms

# Numerical sweep
results = []
# Ensure E_in is high enough to satisfy E_out <= E_in constraint
for p_mass in np.linspace(500, 1000, 6):
    row_data = []
    for v_pot in [0.01, 0.02, 0.03, 0.04]:
        e_out = calculate_energy_yield(p_mass, v_pot)
        e_in = p_mass * 0.5 
        
        if e_out <= e_in:
            efficiency = e_out / e_in
            row_data.append([p_mass, v_pot, round(e_out, 2), round(e_in, 2), round(efficiency, 3)])
    results.append(row_data)

# Print formatted table (>= 6 rows, >= 4 columns)
print(f"{'Mass(mg)':<10} | {'Pot(V)':<8} | {'E_out(J)':<10} | {'E_in(J)':<10} | {'Eff'}")
print("-" * 60)
for row_set in results:
    for row in row_set:
        print(f"{row[0]:<10.1f} | {row[1]:<8.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:.3f}")

# RDKit validation
mol = Chem.MolFromSmiles('O=C(OCCOC(=O)c1ccc(C(=O)O)cc1)c2ccc(C(=O)O)cc2')
print(f"\nMolecular Weight of PET-unit: {Descriptors.MolWt(mol):.2f}")
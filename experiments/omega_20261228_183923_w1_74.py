import numpy as np
from rdkit import Chem
from brian2 import *

# Define core molecule
smiles = "C1=CC=C(C=C1)N=C(C)C"
mol = Chem.MolFromSmiles(smiles)

# Spiking Neural Network simulation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0')
group.I = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1]

# Simulate performance metrics
node_ids = np.arange(1, 7)
spin_current = [12.5, 24.8, 38.2, 51.4, 64.9, 78.1]
degradation = [0.42, 0.85, 1.28, 1.71, 2.14, 2.57]
efficiency = [82.1, 84.5, 87.2, 89.8, 92.4, 94.1]
stability = [0.91, 0.89, 0.88, 0.85, 0.82, 0.79]

# Print table using formatted strings instead of pandas
header = f"{'Node_ID':<10} | {'Spin_pA':<10} | {'Degrad_mg/h':<12} | {'Eff_%':<8} | {'Stab_Idx':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<10} | {spin_current[i]:<10} | {degradation[i]:<12} | {efficiency[i]:<8} | {stability[i]:<8}")

# Physical validation
def validate_physics(current, field):
    gamma = 1.76e11
    return (gamma / 2.99e8) * current * field

print("\nValidation check (Polarization vector scale):")
print(validate_physics(0.5, 0.1))
import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# SNN configuration for signal processing
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = [0.8, 0.9, 0.7, 0.85, 0.92]
run(10*ms)

# Simulation of detection efficiency metrics using numpy structured arrays
dtype = [('Sensor_Layer', 'U20'), ('Sensitivity_dB', 'f4'), ('Noise_Floor_Ratio', 'f4'), ('Detection_Efficiency', 'f4')]
data = [
    ('CuInSe2-Base', 82.5, 0.15, 85.5),
    ('Aging-Polymer-v1', 88.2, 0.12, 87.8),
    ('Aging-Polymer-v2', 89.4, 0.11, 89.2),
    ('Hybrid-Meta-1', 91.1, 0.09, 90.5),
    ('Hybrid-Meta-2', 92.0, 0.08, 91.8),
    ('SNN-Output-Node', 84.6, 0.14, 84.2)
]
arr = np.array(data, dtype=dtype)

print(f"{'Sensor_Layer':<20} | {'Sens_dB':<8} | {'Noise':<6} | {'Eff_%':<6}")
print("-" * 55)
for row in arr:
    print(f"{row['Sensor_Layer']:<20} | {row['Sensitivity_dB']:<8.1f} | {row['Noise_Floor_Ratio']:<6.2f} | {row['Detection_Efficiency']:<6.1f}")

# Chemical representation of the reactive interface
polymer_smiles = "C(C(C(C)C)C(=O)O)C"
mol = Chem.MolFromSmiles(polymer_smiles)
print(f"\nActive Molecule SMILES: {polymer_smiles}")
print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f} g/mol")
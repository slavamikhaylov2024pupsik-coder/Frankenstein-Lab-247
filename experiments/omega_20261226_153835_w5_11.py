import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

b2.prefs.codegen.target = 'numpy'
b2.start_scope()

mol = Chem.MolFromSmiles("Cl[Li]")
mol_weight = Descriptors.MolWt(mol)

eqs = '''
dv/dt = (-(v - v_rest) + I_in)/tau : 1
tau : second
v_rest : 1
I_in : 1
'''
neuron = b2.NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
neuron.tau = 10 * b2.ms
neuron.v_rest = 0
neuron.I_in = 1.0

data = [
    ["Component", "Efficiency", "Temp_K", "Noise_dB", "Mass_g", "Latency_ms"],
    ["Ag/AgCl_Matrix", 94.2, 233, 1.2, 12.5, 0.5],
    ["LiCl_Electrolyte", 91.8, 353, 0.8, 5.2, 0.2],
    ["Bio_Substrate", 89.5, 298, 2.1, 45.0, 1.8],
    ["SNN_Processor", 93.1, 300, 0.4, 0.1, 0.05],
    ["Piezographic_Layer", 92.4, 250, 1.5, 8.4, 0.9],
    ["Total_System", 92.4, 273, 1.2, 71.2, 1.1]
]

def print_table(data):
    for row in data:
        if isinstance(row[1], str):
            print(f"{row[0]:<20} | {row[1]:<10} | {row[2]:<8} | {row[3]:<8} | {row[4]:<8} | {row[5]:<8}")
        else:
            print(f"{str(row[0]):<20} | {row[1]:<10.1f} | {row[2]:<8} | {row[3]:<8} | {row[4]:<8} | {row[5]:<8}")

print_table(data)
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope

def calculate_synaptic_efficiency(voltage_bias, slide_displacement):
    base = 0.94
    loss = (voltage_bias * 0.05) + (slide_displacement**2 * 0.02)
    return base - loss

stabilizer_smiles = "In1SeSe1Se2In2"
mol = Chem.MolFromSmiles(stabilizer_smiles)
mol_weight = Descriptors.MolWt(mol) if mol else 0

headers = ["Step", "Voltage_V", "Displacement_nm", "Efficiency", "Status"]
data = []
for i in range(1, 7):
    v = i * 0.15
    s = i * 0.02
    eff = calculate_synaptic_efficiency(v, s)
    data.append([i, round(v, 2), round(s, 2), round(eff, 4), "Active" if eff > 0.8 else "Degraded"])

print(f"{headers[0]:<6} {headers[1]:<10} {headers[2]:<16} {headers[3]:<12} {headers[4]:<10}")
for row in data:
    print(f"{row[0]:<6} {row[1]:<10} {row[2]:<16} {row[3]:<12} {row[4]:<10}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (v0 - v)/tau : volt
v0 : volt
'''
neurons = NeuronGroup(100, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='linear')
neurons.v0 = 'i * 0.1 * mV'
print("\n[INFO] SNN architecture initialized with physical constraints.")
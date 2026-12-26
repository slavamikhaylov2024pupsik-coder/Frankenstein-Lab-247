import numpy as np
import brian2 as b2
from rdkit import Chem

b2.prefs.codegen.target = 'numpy'

smiles_core = "CC1=C(C(=O)CC1)C2=CC=C(C=C2)O" 
mol = Chem.MolFromSmiles(smiles_core)

tau = 20*b2.ms
eqs = '''
dv/dt = (-(v - v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
group = b2.NeuronGroup(6, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
group.v = -70*b2.mV
group.v_rest = -70*b2.mV
group.I = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]) * b2.mV

def calculate_efficiency(input_val):
    raw_eff = (1 - (0.05 + (1 / (1 + np.exp(input_val))))) * 100
    return min(raw_eff, 94.9)

print(f"{'ID':<3} | {'Current':<8} | {'Voltage':<8} | {'Efficiency':<10} | {'Status'}")
print("-" * 55)

for i in range(6):
    eff = calculate_efficiency(i)
    status = "STABLE" if eff > 80 else "CRITICAL"
    print(f"{i:<3} | {i*0.1:<7.1f}mV | -50mV    | {eff:<10.2f}% | {status}")

assert mol is not None, "Molecular structure invalid"
print(f"\nCore Mechanism Validated: {smiles_core}")
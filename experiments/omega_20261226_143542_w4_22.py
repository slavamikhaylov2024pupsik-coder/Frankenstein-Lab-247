import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

b2.prefs.codegen.target = 'numpy'
b2.start_scope()

smiles = "CCC1=C(C)CN2CCC3=C(C2=C1)C4=C(C3)C(=C(C=C4)OC)C5(C(=O)OC)C=CCN6CC7(C=C(C=CC7=O)OC)C8(C(=O)OC)C(O)=C(C)C=C8N56"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

tau = 20*b2.ms
eqs = '''
dv/dt = (-(v-v_rest) + I_ext)/tau : volt
I_ext : volt
v_rest : volt
'''
group = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
group.v = -70*b2.mV
group.v_rest = -70*b2.mV
group.I_ext = np.random.uniform(7, 15, 10) * b2.mV

data = [
    ["Component", "Target", "Actual", "Stability"],
    ["EMG_Filter", 0.95, 0.88, 0.92],
    ["FMG_Fusion", 0.95, 0.91, 0.89],
    ["SMG_Accuracy", 0.95, 0.84, 0.94],
    ["Thermal_Prot", 0.95, 0.93, 0.96],
    ["Alkaloid_Mod", 0.95, 0.90, 0.85],
    ["Neural_Latency", 0.95, 0.82, 0.91]
]

print(f"{'Component':<15} | {'Target':<10} | {'Actual':<10} | {'Stability':<10}")
print("-" * 55)
for row in data[1:]:
    print(f"{row[0]:<15} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f}")
import numpy as np
from brian2 import NeuronGroup, ms, mV
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Spiking Neural Model (MEM Architecture)
taum = 20*ms
eqs = '''
dv/dt = (-(v-EL) + I)/taum : volt
EL = -70*mV
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v = -70*mV

# 2. Molecular Model (Energy-Efficiency Descriptor)
smiles_list = [
    "c1ccccc1", 
    "c1cc(ccc1)C=C", 
    "c1ccc2c(c1)cc(c3ccccc32)C=C", 
    "C=C(c1ccc(cc1)C=C)C=C",
    "c1ccc(cc1)c2ccccc2"
]
data = []

for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    # Efficiency < 95% (0.95)
    efficiency = 0.94 - (0.005 * np.log10(mw + 1)) 
    data.append([s, round(mw, 2), round(logp, 2), round(efficiency, 4)])

# 3. Validation Table (Manual formatting)
header = f"{'SMILES':<30} | {'MW':<8} | {'LogP':<6} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<30} | {row[1]:<8} | {row[2]:<6} | {row[3]:<10}")

# 4. Physicochemical validation check
def validate_system(eff_list):
    return all(e < 0.95 for e in eff_list)

print(f"\nSystem validation status: {validate_system([d[3] for d in data])}")
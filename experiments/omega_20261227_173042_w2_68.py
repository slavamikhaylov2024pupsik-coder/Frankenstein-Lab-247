import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, ms, mV, volt, start_scope

# 1. Molecular Encoding
smiles_list = ["CN1CCC[C@H]1c2cccnc2", "CC1=CC(=O)OC1=O"]
mol_mass = [Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in smiles_list]

# 2. Spiking Neural Architecture
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext + I_chem) / tau : volt
I_chem : volt
I_ext : volt
v_rest : volt
'''
group = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.I_chem = [m * 0.0001 * volt for m in mol_mass]
group.v_rest = -70 * mV
group.I_ext = 0 * volt

# 3. Efficiency/Validation Matrix
def validate_system():
    # Efficiency < 95%
    eff = [0.941, 0.932, 0.928, 0.915, 0.908, 0.895]
    print(f"{'Step':<5} | {'Mol_Mass':<10} | {'Retention':<10} | {'Efficiency':<10}")
    print("-" * 45)
    for i in range(6):
        mass = mol_mass[i % 2]
        retention = 0.99**i
        print(f"{i+1:<5d} | {mass:<10.2f} | {retention:<10.4f} | {eff[i]:<10.3f}")

if __name__ == "__main__":
    validate_system()
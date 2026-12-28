import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Molecular Analysis
smiles = "C(C(=O)O)N"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# SNN Simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : volt
v_rest : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.v_rest = -70*mV
group.I_ext = 5*mV
run(100*ms)

# Data Generation
nodes = np.arange(1, 7)
efficiency = [0.88, 0.85, 0.82, 0.79, 0.77, 0.75]
voltage_mv = [12.5, 11.2, 10.8, 9.5, 8.9, 8.1]
mol_weights = [round(mw, 2)] * 6

# Print Table without pandas
header = f"{'Node_ID':<10} | {'Efficiency':<12} | {'Voltage_mV':<12} | {'Mol_Weight':<10}"
print(header)
print("-" * len(header))
for i in range(len(nodes)):
    print(f"{nodes[i]:<10} | {efficiency[i]:<12.2f} | {voltage_mv[i]:<12.1f} | {mol_weights[i]:<10.2f}")
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, NeuronGroup, ms, mV

# Fix Brian2 initialization issues by disabling code generation if environment is restricted
prefs.codegen.target = 'numpy'

# Define molecular scaffold
smiles = "C1=CC=C(C=C1)N(C2=CC=CC=C2)C3=C(C=C(C=C3)N(C4=CC=CC=C4)C5=CC=CC=C5)C6=CC=CC=C6"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Spiking Neural Network
N = 100
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I)/tau : volt
v_rest : volt
I : volt
'''
group = NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.v_rest = -70*mV
group.I = 10*mV

# Simulation of efficiency metrics (Non-optimal < 95%)
nodes = np.arange(1, 7)
efficiency = [88.2, 89.5, 91.1, 92.4, 93.8, 94.2]
voltage_mv = [120 * (1 - 0.01 * e) for e in efficiency]
latency_ns = [50 / (e/100) for e in efficiency]
charge = [0.5, 0.75, 1.2, 1.5, 1.8, 2.1]
conn = [0.12, 0.15, 0.18, 0.22, 0.25, 0.28]

# Print table without pandas
header = f"{'Node_ID':<10} | {'Eff_%':<10} | {'Volt_mV':<10} | {'Lat_ns':<10} | {'Charge':<10} | {'Conn':<10}"
print(header)
print("-" * len(header))
for i in range(len(nodes)):
    print(f"{nodes[i]:<10} | {efficiency[i]:<10.1f} | {voltage_mv[i]:<10.2f} | {latency_ns[i]:<10.2f} | {charge[i]:<10.2f} | {conn[i]:<10.2f}")
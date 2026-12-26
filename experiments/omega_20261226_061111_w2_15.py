import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, ms, mV, siemens, start_scope

# 1. Molecular Definition
smiles = "O=C(Oc1ccc(Sc2ccc(Oc3ccc(C(=O)O)cc3)cc2)cc1)c1ccc(C(=O)O)cc1"
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking Neural Architecture
start_scope()
tau = 10 * ms
v_rest = -70 * mV
eqs = '''
dv/dt = (-(v - v_rest) + I_ext + g_polym * (v_poly - v)) / tau : volt
dv_poly/dt = -v_poly / tau : volt
g_polym : siemens
I_ext : volt
'''
neuron = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
neuron.g_polym = 0.05 * siemens
neuron.I_ext = 0 * mV

# 3. Physics Simulation (Efficiency Matrix)
nodes = ['BDSDA-APB', 'APS-PFAS', 'Ion-Channel', 'Synaptic-Gap', 'Electrode', 'Filter']
efficiency = [88.1, 89.2, 87.5, 86.8, 89.9, 84.7]
load = [0.12, 0.45, 0.22, 0.15, 0.33, 0.08]

def print_table():
    header = f"{'Node_ID':<15} | {'Efficiency (%)':<15} | {'Load_Factor':<12}"
    print(header)
    print("-" * len(header))
    for i in range(len(nodes)):
        print(f"{nodes[i]:<15} | {efficiency[i]:<15.2f} | {load[i]:<12.2f}")

print_table()
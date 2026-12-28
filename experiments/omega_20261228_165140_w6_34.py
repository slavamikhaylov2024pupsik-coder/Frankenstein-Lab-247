import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope
from rdkit import Chem
from rdkit.Chem import Descriptors

# Core molecule: Hyoscyamine
smiles = "CN1[C@H]2CC[C@@H]1C[C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# SNN Simulation with explicit scope management
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : volt
v_rest : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.v_rest = -70*mV
group.I_ext = 0*mV

# Physics: Entropy dissipation factor (Efficiency < 95%)
efficiency = 0.92
synapse_weight = 0.5 * efficiency

data = []
for i in range(6):
    v_base = -70.0 + (i * 2.0)
    # Apply molecular weight modulation
    v_modulated = v_base * (1.0 - (mw * 0.0001))
    throughput = (v_modulated * synapse_weight) / 100.0
    data.append([i, v_base, v_modulated, throughput, efficiency, mw])

print(f"{'ID':<3} | {'V_init':<7} | {'V_mod':<7} | {'Throughput':<10} | {'Eff':<4} | {'MolWt'}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<3} | {row[1]:<7.2f} | {row[2]:<7.2f} | {row[3]:<10.4f} | {row[4]:<4.2f} | {row[5]:.2f}")
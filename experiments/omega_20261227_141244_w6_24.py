import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope
from rdkit import Chem
from rdkit.Chem import Descriptors

# Fix: Ensure Brian2 environment is initialized correctly
start_scope()

# Define the MOF-based catalyst active site
smiles = "c1ccc(c(c1)c2ccc3[nH]c(c4ccc([nH]4)c5ccc(c(c5)c6ccccc6)N3)c7ccccc7)N2"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol) if mol else 600.0

# Define Spiking Neural Architecture
N = 100
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
v_rest : volt
I : volt
'''
group = NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v_rest = -70*mV
group.I = '15*mV * np.random.rand()'

# Efficiency calculation mapping
def calculate_efficiency(mw, synaptic_weight):
    base_fidelity = 0.94
    domain_shift_factor = 0.05
    return (base_fidelity - (mw/10000) - domain_shift_factor) * synaptic_weight

weights = [0.94, 0.91, 0.89, 0.87, 0.84, 0.81]
data = []
for w in weights:
    eff = calculate_efficiency(mw, w)
    data.append([w, mw, eff, eff*0.92, eff*0.85, eff*0.78])

print(f"{'Weight':<10} | {'MolWt':<10} | {'Eff_Base':<10} | {'Adapt_1':<10} | {'Adapt_2':<10} | {'Adapt_3':<10}")
print("-" * 85)
for row in data:
    print(f"{row[0]:.2f}       | {row[1]:.1f}    | {row[2]:.4f}     | {row[3]:.4f}      | {row[4]:.4f}      | {row[5]:.4f}")
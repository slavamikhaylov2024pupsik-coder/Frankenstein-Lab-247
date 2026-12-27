import numpy as np
from rdkit import Chem
from brian2 import NeuronGroup, ms, mV, start_scope

# 1. Molecular Representation
smiles = "c1cc(ccc1N)CN"
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking Node Dynamics
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.v_rest = -70*mV
group.I = 10*mV

# 3. Physics Simulation (Stability Constant Analysis)
def calculate_efficiency(eta):
    c_eta = 1.0 / (1.0 - eta + 1e-6)
    return 94.0 - (c_eta * 0.1)

etas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
results = []
for e in etas:
    results.append((e, 1/(1-e), calculate_efficiency(e)))

print(f"{'Eta':<10} | {'Stability_C':<12} | {'Efficiency_%':<12}")
print("-" * 40)
for row in results:
    print(f"{row[0]:<10.1f} | {row[1]:<12.3f} | {row[2]:<12.2f}")
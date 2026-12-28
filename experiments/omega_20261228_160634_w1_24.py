import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular verification
smiles_vincristine_core = "CC1=C2C(C(=O)C3(C(CC4CN(CC5=C4NC6=CC=CC=C56)C3)C2)O)N(C1)C=O"
mol = Chem.MolFromSmiles(smiles_vincristine_core)
mol_weight = Descriptors.MolWt(mol)

# 2. Neural simulation
start_scope()
tau = 10*ms
v_rest = -70*mV
v_threshold = -50*mV
v_reset = -80*mV
degradation_rate = 0.05

eqs = '''
dv/dt = (v_rest - v + g*(100*mV))/tau : volt (unless refractory)
dg/dt = -degradation_rate/ms : 1
'''

G = NeuronGroup(10, eqs, threshold='v > v_threshold', reset='v = v_reset', method='euler')
G.g = 0.5
G.v = v_rest
stat_mon = StateMonitor(G, ['v', 'g'], record=True)

run(100*ms)

# 3. Reporting
times = [0, 20, 40, 60, 80, 100]
results = []
for t in times:
    idx = int(t)
    # Ensure index is within bounds
    idx = min(idx, len(stat_mon.t)-1)
    eff = 94.0 - (stat_mon.g[0][idx] * 2)
    state = "Rigid" if stat_mon.g[0][idx] < 0.3 else "Fluid"
    entropy = 0.1 + (1 - stat_mon.g[0][idx]) * 0.8
    results.append([t, state, float(stat_mon.v[0][idx]/mV), 
                    float(stat_mon.g[0][idx]), entropy, f"{eff:.2f}%"])

print(f"{'Time(ms)':<10} | {'State':<8} | {'Voltage':<10} | {'Cond':<10} | {'Entropy':<8} | {'Eff'}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<8} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<8.3f} | {row[5]}")
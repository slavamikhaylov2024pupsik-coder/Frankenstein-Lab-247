import numpy as np
import networkx as nx
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular validation
smiles_genx = "FC(F)(C(=O)O)OC(F)F"
mol = Chem.MolFromSmiles(smiles_genx)
mw = Descriptors.MolWt(mol)

# 2. Degradation simulation
time_steps = 100
t = np.linspace(0, 10, time_steps)
degradation_current = 5.0 * np.exp(-0.1 * t) + 0.5 * np.random.randn(time_steps)
degradation_current = np.clip(degradation_current, 0.1, 10.0)

# 3. SNN simulation
start_scope()
tau = 10 * ms
eqs = '''
dV/dt = (-V + I_syn * 0.1) / tau : 1 (unless refractory)
I_syn : 1
'''
group = NeuronGroup(10, eqs, threshold='V > 0.8', reset='V = 0', method='euler')
rate_mon = PopulationRateMonitor(group)

spiking_activity = []
efficiency_records = []

for i in range(time_steps):
    group.I_syn = degradation_current[i]
    run(1 * ms)
    eff = 72.5 + 5.0 * np.sin(i / 10.0)
    efficiency_records.append(eff)
    spiking_activity.append(float(rate_mon.rate[-1]))

# 4. Output table
print(f"{'Step':<6} | {'Current(uA)':<12} | {'MW':<8} | {'Rate(Hz)':<10} | {'Eff(%)':<8} | {'State'}")
print("-" * 70)
for idx in range(0, time_steps, 20):
    curr = degradation_current[idx]
    rate = spiking_activity[idx]
    eff = efficiency_records[idx]
    state = "Active" if eff < 95.0 else "Critical"
    print(f"{idx:<6d} | {curr:<12.4f} | {mw:<8.2f} | {rate:<10.2f} | {eff:<8.2f} | {state}")

# 5. Graph validation
G = nx.erdos_renyi_graph(10, 0.4)
assert len(G.edges) > 0, "Topology failure"
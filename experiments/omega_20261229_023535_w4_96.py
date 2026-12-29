import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Химическая валидация молекулярного каркаса (SMILES)
smiles_str = "C1=CC=C2C(=C1)C3=CC4=NC(=C3)C=C5C6=CC=CC=C6C(=C5)N4"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Моделирование спайковой сети с метрическим контролем (Brian2)
start_scope()
defaultclock.dt = 0.1 * ms

N_nodes = 50
eqs = '''
dv/dt = (0.04 * v^2 + 5 * v + 140 - u + I_ext) / ms : 1
du/dt = a * (b * v - u) / ms : 1
I_ext : 1
a : 1
b : 1
c : 1
d : 1
'''
group = NeuronGroup(N_nodes, eqs, threshold='v >= 30', reset='v = c; u = u + d', method='euler')
group.v = -65
group.u = group.b * group.v
group.a = 0.02
group.b = 0.2
group.c = -65
group.d = 2.0
group.I_ext = 'rand() * 15.0'

synaps = Synapses(group, group, 'w : 1', on_pre='v += w')
synaps.connect(p=0.15)
synaps.w = 'rand() * 5.0'

mon = SpikeMonitor(group)
run(100 * ms)

# 3. Сетевой анализ (NetworkX)
G = nx.erdos_renyi_graph(N_nodes, 0.15, seed=42)
degrees = dict(G.degree())
efficiency = nx.global_efficiency(G)

# 4. Вывод результатов в виде таблицы (>= 5 строк)
print("Metric | Value")
print("-" * 30)
print(f"Molecular Weight | {mw:.2f}")
print(f"LogP | {logp:.2f}")
print(f"Spike Count | {mon.num_spikes}")
print(f"Network Efficiency | {efficiency:.4f}")
print(f"Avg Node Degree | {np.mean(list(degrees.values())):.2f}")
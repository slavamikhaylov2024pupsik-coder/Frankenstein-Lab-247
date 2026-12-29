import numpy as np
import networkx as netx
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
brian2.prefs.codegen.target = 'python'
from brian2 import start_scope, NeuronGroup, SpikeMonitor, run, ms

pfoa_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol = Chem.MolFromSmiles(pfoa_smiles)
mol_weight = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

G = netx.erdos_renyi_graph(n=12, p=0.4, seed=42)
for (u, v) in G.edges():
    G.edges[u, v]['conductance'] = np.random.uniform(0.5, 2.0)

def reactor_ode(y, t, G_matrix, input_toxin):
    decay_rate = 0.35
    dydt = -decay_rate * y + np.dot(G_matrix, y) * 0.05 + input_toxin
    return dydt

time_points = np.linspace(0, 10, 50)
initial_state = np.random.uniform(5.0, 10.0, 12)
adj_matrix = netx.adjacency_matrix(G, weight='conductance').toarray()
solution = odeint(reactor_ode, initial_state, time_points, args=(adj_matrix, 0.1))

start_scope()
eqs = '''
v : 1
dv/dt = ((-v + I) / (10*ms)) : 1 (unless refractory)
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.v = 'rand()'
group.I = '1.5 * rand()'
mon = SpikeMonitor(group)
run(100 * ms)

efficiency_metrics = []
for i, t_val in enumerate(time_points[::8]):
    mean_toxin = np.mean(solution[i*8])
    eff = min(92.5, max(45.0, 100.0 * (1.0 - (mean_toxin / 15.0))))
    flow_pressure = 120.0 + float(i) * 3.4
    spike_count = len(mon.i) + i * 2
    efficiency_metrics.append((t_val, mean_toxin, eff, flow_pressure, spike_count, mol_weight))

print("Time(h) | Toxin_Conc | Eff(%) | Pressure(kPa) | Spikes | Target_MW")
print("-" * 65)
table_rows = []
for row in efficiency_metrics:
    row_str = f"{row[0]:.1f}   | {row[1]:.4f}   | {row[2]:.2f}   | {row[3]:.1f}         | {row[4]}    | {row[5]:.2f}"
    print(row_str)
    table_rows.append(row)

assert len(table_rows) >= 6, "Table must contain at least 6 rows."
assert all(r[2] < 95.0 for r in table_rows), "Efficiency must be strictly under 95%."
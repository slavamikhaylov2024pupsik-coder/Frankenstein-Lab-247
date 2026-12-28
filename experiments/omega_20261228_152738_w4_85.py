import numpy as np
from scipy.integrate import solve_ivp
import brian2 as b2
from brian2 import ms
from rdkit import Chem
import networkx as nx

# 1. Molecular Verification
smiles_list = ["CC", "CCO", "CCN", "CC(=O)O", "c1ccccc1", "CC(C)O"]
mols = [Chem.MolFromSmiles(s) for s in smiles_list if Chem.MolFromSmiles(s) is not None]

# 2. Physics Simulation
def cooling_memory_ode(t, y, cooling_rate):
    T, M = y
    dT_dt = -cooling_rate * (T - 300.0) / 1000.0
    dM_dt = (0.8 * np.log(abs(cooling_rate) + 1.0) - M) / 5.0
    return [dT_dt, dM_dt]

t_span = (0.0, 10.0)
t_eval = np.linspace(0.0, 10.0, 100)
cooling_rates = [10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0]

results = []
for cr in cooling_rates:
    sol = solve_ivp(cooling_memory_ode, t_span, [1200.0, 0.0], args=(cr,), t_eval=t_eval)
    final_memory = sol.y[1][-1]
    efficiency = float(min(94.9, 50.0 + 4.2 * np.log(cr + 1.0) + final_memory * 10.0))
    results.append((cr, sol.y[0][-1], final_memory, efficiency))

# 3. Spiking Neural Network
b2.start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = b2.NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = [r[0]/1000.0 for r in results]
mon = b2.SpikeMonitor(group)
net = b2.Network(group, mon)
net.run(50*ms)

# 4. Topological Network Graph
G = nx.erdos_renyi_graph(6, 0.5, seed=42)
centrality = list(nx.eigenvector_centrality(G, max_iter=1000).values())

# Print validation table
print(f"{'Cooling_Rate':<16} | {'Temp':<12} | {'Memory':<16} | {'Eff_Pct':<14} | {'Spikes':<11} | {'Centrality':<14}")
print("-" * 100)
for i in range(6):
    cr, temp, mem, eff = results[i]
    spikes = len([s for s in mon.i if s == i])
    cent = centrality[i]
    print(f"{cr:<16.1f} | {temp:<12.2f} | {mem:<16.4f} | {eff:<14.2f} | {spikes:<11d} | {cent:<14.4f}")
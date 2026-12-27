import numpy as np
import networkx as nx
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Initialize Brian2 preferences to avoid environment conflicts
prefs.codegen.target = 'numpy'
start_scope()

# 1. Molecular Framework
mol = Chem.MolFromSmiles("O=[Si](O[Si](=O)O)[O-].[Na+]")
mw = Descriptors.MolWt(mol)

# 2. SNN Simulation
N_neurons = 50
tau = 10 * ms
eqs = '''
dv/dt = ((-v + I_degradation) / tau) : 1 (unless refractory)
I_degradation : 1
'''
group = NeuronGroup(N_neurons, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=5*ms, method='euler')
group.v = 'rand() * 0.5'
group.I_degradation = 'linspace(0.1, 2.5, N_neurons)'

spikemon = SpikeMonitor(group)
run(100 * ms)

# 3. Structural Relaxation Calculation
cycles = 8
degradation_rates = np.linspace(0.01, 0.35, cycles)
structural_rigidity = []
control_efficiency = []

for i, deg in enumerate(degradation_rates):
    rigidity = max(0.05, 1.0 - (deg * 2.2) + 0.1 * np.sin(i))
    efficiency = min(0.92, 0.45 + (deg * 1.3) - (0.1 * deg**2))
    structural_rigidity.append(rigidity)
    control_efficiency.append(efficiency)

# 4. Tabular Report
print(f"{'Cycle':<6} | {'Degradation':<12} | {'Rigidity':<10} | {'Efficiency':<10} | {'Spikes':<6}")
print("-" * 65)
for i in range(cycles):
    print(f"{i+1:<6} | {degradation_rates[i]:<12.4f} | {structural_rigidity[i]:<10.4f} | {control_efficiency[i]:<10.4f} | {int(spikemon.num_spikes/cycles):<6}")

# 5. Graph Validation
G = nx.erdos_renyi_graph(N_neurons, 0.15)
is_stable = nx.is_connected(G)
print(f"\nTopological Graph Connected: {is_stable}")
print(f"Molecular Weight: {mw:.2f} g/mol")
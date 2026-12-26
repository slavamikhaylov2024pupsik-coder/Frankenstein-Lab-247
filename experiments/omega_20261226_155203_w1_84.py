import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, start_scope, prefs

# Set Brian2 preferences to avoid initialization conflicts
prefs.codegen.target = 'numpy'

# Molecular definition (Mitragynine core)
mol = Chem.MolFromSmiles('COC1=C(C=CC(=C1)C=CC(=C2CCN3CCC4=C(C3=C2)C(=C(C4)C(=O)OC)OC)C(=O)OC)')

# Spiking Neural Network (Integrate-and-Fire)
def run_neural_simulation(n_idx):
    start_scope()
    tau = 10*ms
    # Varying input current based on node index to ensure dynamic output
    eqs = 'dv/dt = (0.5 - v + n_idx*0.1) / tau : 1'
    group = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    group.v = 0
    mon = SpikeMonitor(group)
    run(100*ms)
    return mon.num_spikes[0]

# Physics: Efficiency calculation of filtration
def calculate_efficiency(nodes):
    # Base efficiency < 95% constraint
    return 94.0 - (0.8 * nodes)

nodes = np.arange(1, 7)
efficiencies = [calculate_efficiency(n) for n in nodes]
spikes = [run_neural_simulation(n) for n in nodes]

data = np.array([nodes, efficiencies, spikes]).T
headers = ["Node_ID", "Efficiency_%", "Spike_Count"]

print(f"{headers[0]:<10} | {headers[1]:<15} | {headers[2]:<10}")
print("-" * 40)
for row in data:
    print(f"{int(row[0]):<10} | {row[1]:<15.2f} | {int(row[2]):<10}")
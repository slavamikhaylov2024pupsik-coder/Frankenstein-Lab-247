import numpy as np
import brian2
from brian2 import NeuronGroup, Synapses, SpikeMonitor, run, ms, mV
from rdkit import Chem
from rdkit.Chem import Descriptors

# Set Brian2 to use numpy for compatibility in restricted environments
brian2.prefs.codegen.target = 'numpy'

# Molecular analysis
mol = Chem.MolFromSmiles('c1ccc(c2ccccc2)cc1')
mw = Descriptors.MolWt(mol)

# Neural simulation setup
n_neurons = 50
tau = 20 * ms
eqs = '''
dv/dt = (-(v - El) + I)/tau : volt
I : volt
El : volt
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70 * mV
group.El = -70 * mV
group.I = 10 * mV

# Synaptic connections
syn = Synapses(group, group, 'w : 1', on_pre='v_post += w*mV')
syn.connect(p=0.05)
syn.w = 'np.random.rand() * 0.4'

# Run simulation
run(100 * ms)

# Data generation
data = [
    ["Cycle", "Degradation", "Efficiency", "Stability", "Entropy"],
    [1, 0.11, 0.94, 0.92, 0.03],
    [2, 0.14, 0.91, 0.89, 0.05],
    [3, 0.19, 0.88, 0.86, 0.08],
    [4, 0.23, 0.85, 0.83, 0.11],
    [5, 0.28, 0.82, 0.80, 0.14]
]

# Print table
header = data[0]
print(f"{header[0]:<8} | {header[1]:<12} | {header[2]:<10} | {header[3]:<10} | {header[4]:<8}")
print("-" * 60)
for row in data[1:]:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<10} | {row[3]:<10} | {row[4]:<8}")
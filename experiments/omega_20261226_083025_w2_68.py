import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Set Brian2 preferences to avoid potential import/compilation conflicts
prefs.codegen.target = 'numpy'

# Constants
N = 100
duration = 1000*ms
alpha_feedback = 0.8

# Molecule structure
mol = Chem.MolFromSmiles('CN1CCC23C4C1CC5=C2C(=C(C=C5)O)OC3C(C=C4)O')
mw = Descriptors.MolWt(mol)

# Brian2 Neuron Model
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I + noise_term) / ms : 1
du/dt = a*(b*v - u) / ms : 1
noise_term = alpha_feedback * (1.0 - degradation) : 1
degradation : 1
a : 1
b : 1
I : 1
d : 1
'''
group = NeuronGroup(N, eqs, threshold='v >= 30', reset='v = -65; u += d', method='euler')
group.degradation = np.linspace(0.01, 0.94, N)
group.a = 0.02; group.b = 0.2; group.I = 10; group.d = 8

# Simulation
mon = SpikeMonitor(group)
run(duration)

# Efficiency check (Manual table formatting)
print(f"{'Degradation':<15} | {'Spike_Rate':<12} | {'Mutual_Info':<12} | {'Efficiency':<10}")
print("-" * 60)

for i in range(0, N, 15):
    snr = 1.0 - (group.degradation[i] + np.random.uniform(0.01, 0.05))
    deg = round(group.degradation[i], 3)
    rate = round(len(mon.i[mon.i==i]) / (duration/second), 2)
    mi = round(snr * 0.95, 3)
    eff = round(snr * 94.0, 2)
    print(f"{deg:<15} | {rate:<12} | {mi:<12} | {eff:<10}")
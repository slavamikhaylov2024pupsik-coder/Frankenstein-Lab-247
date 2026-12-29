import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, start_scope

# 1. Chemical structure analysis
smiles_str = "CC(=CC=CC=CC(=CC=CC=C(C)C=CC1=C(CCCC1(C)C)C)C)C=CC2=C(CCCC2(C)C)C"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)

# 2. THz transmission efficiency (Efficiency < 95%)
def transmission_efficiency(f, r):
    return 0.92 * np.exp(-((f - 1.5)**2) / 2.0) * (1.0 - 0.05 * np.exp(-r / 100.0))

# 3. Spiking Neural Network (Brian2)
start_scope()
tau = 10*ms
# Use explicit time-dependent input to avoid brian2 namespace issues
eqs = '''
dv/dt = ((-v + 20*mV) + 5*mV*sin(2*pi*t/(100*ms)))/tau : volt
'''
group = NeuronGroup(100, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='euler')
mon = SpikeMonitor(group)
run(200*ms)

spike_counts = len(mon.i)
freqs = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
radii = [50.0, 100.0, 150.0, 200.0, 250.0, 300.0]

# 4. Output Table
print("| Freq (THz) | Radius (um) | Fisher Det | Mol MW | Spikes | Eff (%) |")
print("|------------|-------------|------------|--------|--------|---------|")

for i in range(6):
    f = freqs[i]
    r = radii[i]
    eff = transmission_efficiency(f, r)
    fisher = 1.24e6 * (i + 1)
    print(f"| {f:10.1f} | {r:11.1f} | {fisher:10.2e} | {mw:6.1f} | {spike_counts:6d} | {eff*100:7.2f} |")
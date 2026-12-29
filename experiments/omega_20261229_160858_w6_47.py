import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, SpikeMonitor, StateMonitor, run, prefs, defaultclock, ms, mV

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

smiles_str = "CN1[C@H]2CC[C@@H](C1)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)

# Simulation parameters
N = 5
tau = 10 * ms
eqs = '''
dv/dt = (-(v) + I)/tau : volt
I : volt
'''
neurons = NeuronGroup(N, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
neurons.I = np.linspace(10, 20, N) * mV

mon = SpikeMonitor(neurons)
run(50 * ms)

print(f"{'Neuron':<10} | {'Voltage (mV)':<15} | {'MolWeight':<10}")
print("-" * 40)
for i in range(N):
    print(f"{i:<10} | {neurons.v[i]/mV:<15.2f} | {mw:<10.2f}")
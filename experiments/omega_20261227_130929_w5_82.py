import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
from sympy import symbols, Eq, solve

# 1. Molecular Modeling (RDKit)
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C(=O)O')
mw = Descriptors.MolWt(mol)

# 2. Spiking Neural Architecture (Brian2)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - E_leak) + I)/tau : volt
I : volt
E_leak : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.E_leak = -70*mV
group.I = 5*mV
monitor = SpikeMonitor(group)
run(100*ms)

# 3. Physics Simulation Table (Numpy)
ions = np.array([10, 50, 100, 200, 500, 1000])
bias = 0.92
efficiency = (1 - np.exp(-ions/300)) * bias

print(f"{'Conc(uM)':<10} | {'Efficiency':<10} | {'Spikes':<6} | {'Status'}")
print("-" * 45)
for i in range(len(ions)):
    # Accessing spike count from the first neuron in the group
    spike_count = len(monitor.spike_trains()[0])
    status = 'ACTIVE' if efficiency[i] > 0.4 else 'LOW'
    print(f"{ions[i]:<10d} | {efficiency[i]:.4f}     | {spike_count:<6d} | {status}")

# 4. Symbolic Physics (SymPy)
x = symbols('x')
eqn = Eq(0.94 * x - 100, 0)
sol = solve(eqn, x)
print(f"\nRequired concentration for saturation threshold: {float(sol[0]):.2f}")
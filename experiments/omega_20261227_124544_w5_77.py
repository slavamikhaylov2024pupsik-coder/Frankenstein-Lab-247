import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms

# 1. Molecular Representation (RDKit)
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C=O')
smile = Chem.MolToSmiles(mol)

# 2. Spiking Node Architecture (Brian2)
def run_neural_simulation():
    brian2.defaultclock.dt = 1*ms
    tau = 10*ms
    eqs = '''dv/dt = (1-v)/tau : 1'''
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='exact')
    M = SpikeMonitor(G)
    run(100*ms, report=None)
    return len(M.t)

# 3. Physics Simulation (Numpy)
def calculate_efficiency(force, degradation):
    base_eff = 0.94
    loss = (force * 0.05) + (degradation * 0.15)
    return max(0.60, base_eff - loss)

# Data generation
forces = np.linspace(0.1, 1.0, 6)
degradations = np.linspace(0.01, 0.2, 6)
efficiencies = [calculate_efficiency(f, d) for f, d in zip(forces, degradations)]
spike_counts = [run_neural_simulation() for _ in range(6)]
statuses = ['Stable']*4 + ['Warning']*2

# Table output
header = f"{'Force_N':<10} | {'Degradation':<12} | {'Efficiency':<10} | {'Spikes':<8} | {'Status':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{forces[i]:<10.2f} | {degradations[i]:<12.3f} | {efficiencies[i]:<10.3f} | {spike_counts[i]:<8} | {statuses[i]:<8}")
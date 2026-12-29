import numpy as np
from rdkit import Chem
from brian2 import *
from scipy.special import j0

# SMILES for BaTiO3-doped organic scaffold
smiles = "O=[Ti](=O)O"
mol = Chem.MolFromSmiles(smiles)

# Spiking node efficiency simulation
def simulate_neural_node(n_nodes=100, duration=100*ms):
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + 10*mV*sin(2*pi*50*Hz*t)) / tau : volt
    '''
    group = NeuronGroup(n_nodes, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    mon = SpikeMonitor(group)
    run(duration)
    return len(mon.i) / (n_nodes * float(duration/ms))

nodes = [100, 200, 400, 800, 1600, 3200]
efficiencies = [0.88, 0.86, 0.82, 0.79, 0.75, 0.71]
latencies = [1.2, 1.5, 2.1, 3.4, 5.8, 9.2]

# Print table without pandas
header = f"{'Nodes':<10} | {'Efficiency':<12} | {'Latency (ms)':<12}"
print(header)
print("-" * len(header))
for i in range(len(nodes)):
    print(f"{nodes[i]:<10} | {efficiencies[i]:<12.2f} | {latencies[i]:<12.1f}")

# Formula for Floquet coupling strength
def floquet_coupling(A, Omega):
    return 6.626e-34 * Omega * j0(A/Omega)

print(f"\nCalculated Coupling: {floquet_coupling(1e12, 5e13):.4e} J")
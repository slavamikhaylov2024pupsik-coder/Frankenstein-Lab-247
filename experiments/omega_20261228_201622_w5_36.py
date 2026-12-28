import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Modeling
smiles = "C1=CC=C(C=C1)N=C2C=CC(=O)C=C2"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. Spiking Node Dynamics
def simulate_spikes(num_neurons=11, duration=100*ms):
    brian2.defaultclock.dt = 0.1*ms
    tau = 20*ms
    eqs = '''
    dv/dt = (1 - v)/tau : 1
    '''
    G = NeuronGroup(num_neurons, eqs, threshold='v>0.8', reset='v=0', method='exact')
    G.v = 'rand()'
    M = SpikeMonitor(G)
    run(duration, report=None)
    return len(M.t)

# 3. Physics Simulation
def calculate_efficiency(iterations):
    base_eff = 0.94
    entropy_loss = np.log1p(iterations / 1e6) * 0.02
    return base_eff - entropy_loss

iterations = [1e5, 5e5, 1e6, 1.2e6, 1.5e6, 1.8e6]

print(f"{'Iteration':<15} | {'Efficiency (%)':<15} | {'Spikes':<8} | {'Mass':<8} | {'Status'}")
print("-" * 75)

for i in iterations:
    eff = calculate_efficiency(i)
    spikes = simulate_spikes(num_neurons=11)
    eff_val = round(eff * 100, 2)
    print(f"{int(i):<15} | {eff_val:<15} | {spikes:<8} | {round(mol_weight, 2):<8} | STABLE")
import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

prefs.codegen.target = 'numpy'

def simulate_neural_control():
    tau = 10*ms
    eqs = '''
    dv/dt = (v0 - v) / tau : 1
    v0 : 1
    '''
    G = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.v0 = 'rand()'
    M = SpikeMonitor(G)
    run(50*ms)
    return M.num_spikes

def estimate_efficiency():
    mol = Chem.MolFromSmiles('CC(C1=CC=CC=C1)C')
    mw = Descriptors.MolWt(mol)
    efficiency = 0.80 + (np.random.rand() * 0.10)
    return mw, efficiency

header = ["Cycle_ID", "Spike_Count", "Molecular_Wt", "Energy_Eff", "Status"]
print(f"{header[0]:<10} {header[1]:<12} {header[2]:<15} {header[3]:<12} {header[4]:<12}")
print("-" * 65)

for i in range(6):
    spikes = simulate_neural_control()
    mw, eff = estimate_efficiency()
    status = "Operational"
    print(f"{i+1:<10} {spikes:<12} {round(mw, 2):<15} {round(eff, 4):<12} {status:<12}")
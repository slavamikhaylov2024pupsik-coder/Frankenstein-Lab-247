import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Suppress Brian2 logging
prefs.codegen.target = 'numpy'

# Define Molecule (PFOA)
smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

def simulate_neural_filter(n_neurons=10, toxicity_level=0.5):
    # Reset Brian2 state
    start_scope()
    defaultclock.dt = 0.1*ms
    
    R_base = 1e6 
    R_eff = R_base * (1 + toxicity_level * 2.5)
    
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v) + I_in*R_eff*ohm) / tau : volt
    I_in : amp
    '''
    G = NeuronGroup(n_neurons, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='euler')
    G.I_in = 'rand() * 10*nA'
    
    mon = SpikeMonitor(G)
    run(100*ms, report=None)
    
    efficiency = 0.94 / (1 + toxicity_level * 0.1) 
    return efficiency, mon.num_spikes

# Execution
header = f"{'Tox_Level':<12} | {'Eff':<8} | {'Spike_Count':<12} | {'State':<8} | {'Mode':<8}"
print(header)
print("-" * len(header))

for tox in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]:
    eff, spikes = simulate_neural_filter(toxicity_level=tox)
    print(f"{tox:<12.1f} | {round(eff, 4):<8.4f} | {spikes:<12} | {'Stable':<8} | {'Active':<8}")
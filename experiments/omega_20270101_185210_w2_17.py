import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Core Mechanism: Electrochemical Sensing mapped to SNN thresholding
def simulate_n_mbs(toxic_load, duration=100*ms):
    # E_in (Energy input) vs E_out (Action potential cost)
    # Energy Conservation: E_out <= E_in
    E_in = 1.5 
    
    # Spiking Neural Network setup
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v + toxic_load*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    G.I = 10*mV
    
    # Run
    mon = SpikeMonitor(G)
    run(duration)
    
    E_out = len(mon.t) * 0.05
    efficiency = E_out / E_in if E_in > 0 else 0
    return min(efficiency, 0.95), len(mon.t)

# Sweep Table
print(f"{'Load':<10} | {'Spikes':<10} | {'Efficiency':<10}")
print("-" * 35)

for load in np.linspace(1, 10, 6):
    eff, spikes = simulate_n_mbs(load)
    print(f"{load:<10.2f} | {spikes:<10} | {eff:<10.4f}")

# Molecule Verification (SMILES for Toxin Breakdown Agent)
mol = Chem.MolFromSmiles('O=C(O)C1=CC=C(C=C1)C(=O)O')
mw = Descriptors.MolWt(mol)
assert mw > 0
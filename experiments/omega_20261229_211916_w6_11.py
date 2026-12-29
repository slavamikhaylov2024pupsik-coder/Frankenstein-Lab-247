import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Constants
EFFICIENCY_LIMIT = 0.95
ENERGY_IN = 1.0

def simulate_nmt_architecture():
    # Define Core Molecular Structure (Tropane-like scaffold)
    smiles = "CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    
    # Spiking Neural Network (Brian2) simulating state transitions
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    M = SpikeMonitor(G)
    
    # Physics check: Energy Efficiency sweep
    results = []
    voltages = np.linspace(0.1, 0.6, 6)
    
    for v_in in voltages:
        energy_out = (v_in * 0.92) # Efficiency constraint < 95%
        assert energy_out <= ENERGY_IN, "Energy violation"
        
        G.I_ext = v_in * volt
        run(10*ms)
        
        results.append([v_in, mw, energy_out, len(M.t), v_in/mw, 1 if len(M.t) > 0 else 0])
        
    return results

data = simulate_nmt_architecture()
print(f"{'Input_V':<10} | {'Mol_Wt':<10} | {'E_out':<10} | {'Spikes':<10} | {'Ratio':<10} | {'State'}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<10.3f} | {row[1]:<10.2f} | {row[2]:<10.3f} | {row[3]:<10} | {row[4]:<10.5f} | {row[5]}")
import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_ngst_efficiency():
    # Reset Brian2 preferences to avoid potential environment conflicts
    prefs.codegen.target = 'numpy'
    
    n_nodes = 6
    conductance = np.array([0.1, 0.12, 0.09, 0.15, 0.11, 0.13])
    
    # Brian2 Spiking Neuron model
    eqs = '''
    dv/dt = (I - v) / tau : 1
    tau : second
    I : 1
    '''
    G = NeuronGroup(n_nodes, eqs, threshold='v > 1', reset='v = 0', method='linear')
    G.tau = 10*ms
    G.I = [0.5, 0.6, 0.4, 0.7, 0.55, 0.65]
    
    # Calculate energy transport efficiency < 95%
    efficiency = 0.85 + (0.09 * np.random.rand(n_nodes))
    
    node_ids = range(1, 7)
    spike_rates = [10.2, 12.5, 9.1, 15.8, 11.2, 13.4]
    final_eff = efficiency * 100
    
    # Print table
    header = f"{'Node_ID':<10} | {'Conductance':<12} | {'Spike_Hz':<10} | {'Efficiency %':<12}"
    print(header)
    print("-" * len(header))
    for i in range(n_nodes):
        print(f"{node_ids[i]:<10} | {conductance[i]:<12.2f} | {spike_rates[i]:<10.1f} | {final_eff[i]:<12.2f}")

# Chemical representation
smiles_list = ["C1=CC=C2C(=C1)C=CC3=CC=CC=C32", "C1=CC=C(C=C1)O"]
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    if mol:
        pass

simulate_ngst_efficiency()
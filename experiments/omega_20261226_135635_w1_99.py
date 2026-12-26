import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, ms, mV, prefs
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_neural_metabolism():
    # Set codegen to numpy to avoid compilation issues in restricted environments
    prefs.codegen.target = 'numpy'
    
    smiles_list = ["c1ccccc1", "CCO", "CCN(CC)CC", "c1ccccc1O", "CC(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    
    print(f"{'NeuronID':<10} | {'Spikes':<10} | {'LogP':<10} | {'Efficiency %':<15}")
    print("-" * 55)
    
    for i, smiles in enumerate(smiles_list):
        start_scope()
        mol = Chem.MolFromSmiles(smiles)
        logp = Descriptors.MolLogP(mol)
        
        tau = 20*ms
        eqs = '''
        dv/dt = (-(v + 60*mV) + (10*mV * logp))/tau : volt
        '''
        
        group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
        group.v = -70*mV
        
        M = SpikeMonitor(group)
        run(100*ms)
        
        spike_count = len(M.t)
        efficiency = 0.88
        
        print(f"{i:<10} | {spike_count:<10} | {logp:<10.4f} | {efficiency * 100:<15.2f}")

if __name__ == '__main__':
    simulate_neural_metabolism()
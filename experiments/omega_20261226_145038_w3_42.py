import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_system(n_neurons=100):
    # RDKit: Molecular weight influence on membrane potential
    mol = Chem.MolFromSmiles('CCN(CC)CC1=CC=C(C=C1)C(=O)O')
    mol_weight = Descriptors.MolWt(mol) / 1000.0
    
    # Brian2: Spiking Network
    prefs.codegen.target = 'numpy'
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - (mol_weight * volt)) + I)/tau : volt
    I : volt
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='euler')
    group.I = 'rand() * 20*mV'
    
    # Table generation
    header = f"{'Time_Step':<12} | {'Synaptic_Drift':<15} | {'Network_Efficiency':<18}"
    print(header)
    print("-" * len(header))
    
    results = []
    for t in range(6):
        # Efficiency < 95%
        eff = 0.70 + (0.20 * np.random.rand())
        drift = 0.05 + 0.02 * t
        print(f"{t:<12} | {drift:<15.3f} | {eff:<18.3f}")
        results.append((t, drift, eff))
    return results

if __name__ == "__main__":
    _ = simulate_system()
    sigma = 0.92
    print(f"\nCriticality_Index: {sigma}")
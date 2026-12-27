import numpy as np
from brian2 import *
from rdkit import Chem

# SMILES for PFOA-derivative precursor
# C8HF15O2 - Perfluorooctanoic acid
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)

def simulate_filtration_network():
    # Spiking Neural Network mimicking filtration threshold
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    tau : second
    '''
    G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.tau = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]*ms
    G.I = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
    
    # Simulate efficiency decay (Efficiency < 95%)
    cycles = np.arange(1, 7)
    efficiency = 94.5 - (cycles * 1.2)
    load = cycles * 0.15
    
    print(f"{'Cycle':<10} | {'Efficiency (%)':<15} | {'Load Factor':<15}")
    print("-" * 45)
    for i in range(len(cycles)):
        print(f"{cycles[i]:<10} | {efficiency[i]:<15.2f} | {load[i]:<15.2f}")

simulate_filtration_network()
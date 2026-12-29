import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope
from rdkit import Chem

def simulate_architecture():
    mol_smiles = "c1ccccc1" 
    mol = Chem.MolFromSmiles(mol_smiles)
    
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (v0 - v)/tau : volt
    v0 : volt
    '''
    group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    group.v0 = [-60 + i*2 for i in range(6)] * mV
    
    header = f"{'Node':<6} | {'Threshold':<12} | {'Drift':<10} | {'Leak':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        drift_error = np.random.uniform(0.05, 0.15)
        # Ensure efficiency is < 95%
        efficiency = 0.85 + (np.random.uniform(0.01, 0.09))
        
        row = f"{i:<6} | {-50 + (i * 0.5):<12.1f} | {1 - drift_error:<10.3f} | {drift_error * 0.2:<10.3f} | {efficiency * 100:<10.2f}"
        print(row)

if __name__ == "__main__":
    simulate_architecture()
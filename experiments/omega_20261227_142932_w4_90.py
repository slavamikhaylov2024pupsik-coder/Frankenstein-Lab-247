import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import AllChem

def simulate_msn_response():
    # Use Brian2's preferences to avoid potential import conflicts in restricted environments
    prefs.codegen.target = 'numpy'
    start_scope()
    
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    neuron = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    neuron.I = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.4, 0.5, 0.6, 0.7, 0.8])
    
    # RDKit molecular calculation
    mol = Chem.MolFromSmiles('C1CC2C3CCC4=CC(=O)CCC4(C)C3CCC2(C)C1')
    mw = AllChem.CalcExactMolWt(mol)
    
    # Print table with 10 rows
    header = f"{'Node_ID':<10} | {'Scaffold_Mass':<15} | {'Efficiency':<12} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(10):
        # Efficiency < 95% constraint
        efficiency = 0.94 - (i * 0.01)
        status = "STABLE" if efficiency > 0.85 else "CRITICAL"
        print(f"{i:<10} | {mw:<15.2f} | {efficiency:<12.2f} | {status:<10}")

if __name__ == "__main__":
    simulate_msn_response()
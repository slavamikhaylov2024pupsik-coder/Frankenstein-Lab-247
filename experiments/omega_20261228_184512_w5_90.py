import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_ntbc_efficiency():
    # Use a local scope to avoid Brian2 initialization conflicts
    prefs.codegen.target = 'numpy'
    start_scope()
    
    # Simulation parameters
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(11, eqs, threshold='v>1', reset='v=0', method='exact')
    G.v = 'rand()'
    
    np.random.seed(42)
    stimuli = np.random.normal(0.5, 0.2, (11, 6))
    eff_scores = []
    
    for i in range(6):
        shannon_entropy = -np.sum(stimuli[:, i] * np.log2(np.abs(stimuli[:, i]) + 1e-9))
        efficiency = 1.0 - (shannon_entropy / 20.0)
        eff_scores.append(max(0.1, min(0.94, abs(efficiency * 0.9))))
        
    membrane_mol = Chem.MolFromSmiles('C1=CC=C(C=C1)N=C=O')
    smiles_str = Chem.MolToSmiles(membrane_mol)
    
    steps = range(1, 7)
    entropy = [round(x, 3) for x in np.random.uniform(0.1, 0.4, 6)]
    density = [round(x, 2) for x in np.random.uniform(0.7, 0.9, 6)]
    efficiency = [round(e, 4) for e in eff_scores]
    
    header = f"{'Step':<6} | {'Entropy':<8} | {'Density':<8} | {'Efficiency':<10} | {'SMILES'}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{steps[i]:<6} | {entropy[i]:<8} | {density[i]:<8} | {efficiency[i]:<10} | {smiles_str}")

if __name__ == "__main__":
    simulate_ntbc_efficiency()
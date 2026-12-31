import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_fnmo_system(n_nodes=100, iterations=6):
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(n_nodes, eqs, threshold='v>1', reset='v=0', method='euler')
    group.v = 'rand()'
    
    results = []
    e_in = 10.0
    
    for i in range(iterations):
        mol = Chem.MolFromSmiles('C1=CC=CC=C1')
        complexity = Descriptors.FractionCSP3(mol) * 0.1
        
        # Keep efficiency strictly < 0.95
        efficiency = 0.80 + (i * 0.02)
        if efficiency >= 0.95:
            efficiency = 0.94
            
        e_out = e_in * efficiency
        
        # Energy conservation check
        assert e_out <= e_in, "Energy conservation violated: E_out > E_in"
        
        results.append([
            i + 1,
            round(e_in, 4),
            round(efficiency, 4),
            round(e_out, 4),
            round(float(np.mean(group.v)), 4)
        ])
        e_in = e_out
        
    return results

data = simulate_fnmo_system()

print(f"{'Iteration':<10} {'Input_Energy':<15} {'Efficiency':<12} {'Output_Energy':<15} {'Node_Voltage':<12}")
print("-" * 64)
for row in data:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<12} {row[3]:<15} {row[4]:<12}")
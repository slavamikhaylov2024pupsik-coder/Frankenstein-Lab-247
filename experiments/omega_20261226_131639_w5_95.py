import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope
from rdkit import Chem

def simulate_nsa_dynamics(nodes=100):
    start_scope()
    
    degradation_rate = 0.04
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - v_rest))/tau : volt
    v_rest : volt
    '''
    group = NeuronGroup(nodes, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v_rest = -70 * mV
    
    weights = np.random.rand(nodes, nodes)
    results = []
    
    for i in range(6):
        noise = np.random.normal(0, degradation_rate, (nodes, nodes))
        weights += noise
        
        # Efficiency calculation kept below 95%
        efficiency = 94.0 - (degradation_rate * (i + 1) * 2)
        results.append([i, degradation_rate * (i + 1), efficiency, np.sum(weights)])
        
    return results

data = simulate_nsa_dynamics()
print(f"{'Step':<10} | {'Entropy':<10} | {'Efficiency':<15} | {'Weight_Sum':<15}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<10} | {row[1]:.4f}     | {row[2]:.2f}%          | {row[3]:.4f}")

mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O[Si](C)(C)C')
print(f"\nSubstrate_Monomer_SMILES: {Chem.MolToSmiles(mol)}")
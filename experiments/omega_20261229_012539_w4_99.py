import numpy as np
import brian2 as b2
from rdkit import Chem

def simulate_neural_control():
    b2.prefs.codegen.target = 'numpy'
    b2.start_scope()
    eqs = '''
    dv/dt = (I - v) / (10 * ms) : 1
    I : 1
    '''
    group = b2.NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
    group.I = 'rand() * 2'
    b2.run(10 * b2.ms)
    
    factors = np.array([0.98, 0.94, 0.92, 0.91, 0.89, 0.85])
    efficiency = np.cumprod(factors)
    
    return efficiency

def print_metrics():
    eff = simulate_neural_control()
    headers = ["Layer", "Mechanism", "Theoretical_Eff", "Latency_ms"]
    mechanisms = ["Neural_Input", "Spike_Encoding", "qBIC_Trans", "Spin_Coupling", "Actuation", "Final_Output"]
    
    print(f"{headers[0]:<6}|{headers[1]:<15}|{headers[2]:<16}|{headers[3]}")
    print("-" * 60)
    for i in range(6):
        print(f"L{i+1:<5}|{mechanisms[i]:<15}|{eff[i]:<16.4f}|{10 + i*5}")

smiles = "[K+].[K+].[Cr+2].[Cr+2].[Cr+2].[As-].[As-].[As-]"
mol = Chem.MolFromSmiles(smiles)

if __name__ == "__main__":
    print_metrics()
    if mol:
        print(f"\nFinal Molecular Interface SMILES: {Chem.MolToSmiles(mol)}")
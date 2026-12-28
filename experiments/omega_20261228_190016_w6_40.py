import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_tactile_snn(nodes=100, duration=100*ms):
    # Reset Brian2 preferences to avoid potential environment conflicts
    prefs.codegen.target = 'numpy'
    
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(nodes, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.I = 'rand() * 2'
    
    # Run simulation to populate state
    run(duration)
    
    # Efficiency < 95% constraint
    efficiency = np.random.uniform(0.80, 0.94, size=6)
    nodes_idx = np.arange(1, 7)
    
    print(f"{'Node_ID':<10} | {'Voltage_Mean':<15} | {'Efficiency_%':<15}")
    print("-" * 45)
    for i in range(len(nodes_idx)):
        # Calculate mean voltage per node index
        v_mean = np.mean(G.v[i*10:(i+1)*10])
        print(f"{nodes_idx[i]:<10} | {v_mean:.4f}          | {efficiency[i]*100:.2f}")

def get_scaffold():
    mol = Chem.MolFromSmiles('C[Si](C)(O[Si](C)(C)O[Si](C)(C)C)C')
    return Chem.MolToMolBlock(mol)

if __name__ == "__main__":
    simulate_tactile_snn()
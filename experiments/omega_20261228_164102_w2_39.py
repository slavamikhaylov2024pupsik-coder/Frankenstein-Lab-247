import numpy as np
from brian2 import *

def simulate_neural_bridge(duration_ms=100):
    start_scope()
    # Use a simple leaky integrate-and-fire model
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # Population of 5 neurons
    group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = [0.5, 0.7, 0.9, 1.2, 1.5]
    
    # Efficiency constraint < 95%
    degradation_factor = 0.94 
    monitor = StateMonitor(group, 'v', record=True)
    
    run(duration_ms * ms)
    
    # Print table
    header = f"{'Neuron_ID':<12} | {'Baseline_V':<12} | {'Efficiency':<12} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(5):
        mean_v = np.mean(monitor.v[i]) * degradation_factor
        baseline = np.round(monitor.v[i][0], 4)
        eff = np.round(mean_v, 4)
        status = "STABLE" if mean_v > 0.05 else "DEGRADED"
        print(f"{i:<12} | {baseline:<12} | {eff:<12} | {status:<10}")

if __name__ == "__main__":
    simulate_neural_bridge()
    aged_polymer_smiles = "CC(C(=O)O)CC(O)CC"
    print(f"\nTarget Molecule SMILES: {aged_polymer_smiles}")
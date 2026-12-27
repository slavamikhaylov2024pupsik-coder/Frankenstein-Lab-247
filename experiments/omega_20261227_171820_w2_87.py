import numpy as np
from brian2 import *

def simulate_degradation_cycle(n_nodes=10, duration=100*ms):
    start_scope()
    eqs = '''
    dv/dt = (I_degradation - v) / (10*ms) : 1
    I_degradation : 1
    '''
    neurons = NeuronGroup(n_nodes, eqs, threshold='v > 0.8', reset='v = 0')
    neurons.I_degradation = '0.5 + 0.4 * rand()'
    
    mon = StateMonitor(neurons, 'v', record=True)
    run(duration)
    
    # Header
    print(f"{'Node_ID':<10} | {'Degradation':<12} | {'Rigidity':<10} | {'Efficiency':<10}")
    print("-" * 55)
    
    for i in range(n_nodes):
        efficiency = np.mean(mon.v[i]) / 0.95
        deg = float(neurons.I_degradation[i])
        rig = float(np.std(mon.v[i]))
        
        print(f"{i:<10} | {deg:<12.4f} | {rig:<10.4f} | {efficiency:<10.4f}")

simulate_degradation_cycle()

smiles_scaffold = "C1=C(C=C2C(=C1)O[Si](O)(O)O2)O" 
print(f"\nSMILES_Interface: {smiles_scaffold}")
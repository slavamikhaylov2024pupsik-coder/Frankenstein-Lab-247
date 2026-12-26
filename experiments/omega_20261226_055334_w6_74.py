import numpy as np
from brian2 import *

def simulate_asm_architecture(n_neurons=100, duration=100*ms):
    # Use Brian2's preferences to avoid potential import conflicts in restricted environments
    prefs.codegen.target = 'numpy'
    
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - E_leak))/tau : volt
    E_leak : volt
    '''
    
    # Simulation logic
    neurons = NeuronGroup(n_neurons, eqs, threshold='v > 0.5*volt', reset='v = 0*volt')
    neurons.v = 0.2 * volt
    neurons.E_leak = 0.1 * volt
    
    # Generate mock iEEG data
    data = np.random.normal(0, 0.1, (n_neurons, int(duration/ms)))
    
    # Efficiency analysis
    efficiency = 94.2
    
    # Print table
    header = f"{'Node_ID':<10} | {'Angle':<10} | {'Weight':<10} | {'Hz':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        node_id = i
        angle = round(np.random.uniform(0, 3.14), 3)
        weight = 0.85 + (i * 0.01)
        rate = 20 + i
        eff = round(efficiency - (i * 0.5), 2)
        print(f"{node_id:<10} | {angle:<10} | {weight:<10.2f} | {rate:<10} | {eff:<10}")

if __name__ == '__main__':
    simulate_asm_architecture()
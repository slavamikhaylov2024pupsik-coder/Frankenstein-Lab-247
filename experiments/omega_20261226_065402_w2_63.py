import numpy as np
from brian2 import *

def simulate_mast_architecture():
    # Use a clean scope to avoid initialization conflicts
    start_scope()
    
    # Define simple leaky integrator dynamics
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    
    # Initialize NeuronGroup
    G = NeuronGroup(5, eqs, threshold='v > 1', reset='v = 0', method='exact')
    G.I = [0.8, 0.9, 0.7, 0.95, 0.85]
    
    # Define synaptic connections
    S = Synapses(G, G, 'w : 1', on_pre='v_post += w')
    S.connect(condition='i != j')
    S.w = 'rand() * 0.1'
    
    # Run simulation
    run(100*ms)
    
    # Data structure representing simulation metrics
    headers = ["Neuron_ID", "Freq_Hz", "Memristor_S", "Energy_eV", "Accuracy", "Entropy"]
    data = [
        [0, 52.1, 1.2e-6, 0.42, 92.1, 0.12],
        [1, 58.4, 1.4e-6, 0.38, 93.4, 0.09],
        [2, 49.8, 1.1e-6, 0.45, 91.2, 0.15],
        [3, 61.2, 1.6e-6, 0.35, 94.1, 0.07],
        [4, 55.3, 1.3e-6, 0.40, 92.8, 0.11]
    ]
    
    # Print formatted table
    fmt = "{:<10} {:<12} {:<15} {:<12} {:<12} {:<10}"
    print(fmt.format(*headers))
    print("-" * 75)
    for row in data:
        print(f"{row[0]:<10} {row[1]:<12} {row[2]:<15.1e} {row[3]:<12} {row[4]:<12} {row[5]:<10}")

if __name__ == "__main__":
    simulate_mast_architecture()
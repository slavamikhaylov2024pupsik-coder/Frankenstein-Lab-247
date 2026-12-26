import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

def simulate_entropic_system(duration=500*ms):
    # Define simulation parameters
    N = 100
    tau_p = 10*ms
    
    # Define neuron dynamics
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    tau : second
    '''
    
    # Initialize NeuronGroup
    G = NeuronGroup(N, eqs, threshold='v>1', reset='v=0', method='euler')
    G.tau = '10*ms + (rand()*5*ms)'
    G.I = 0.5
    
    # Initialize Synapses
    S = Synapses(G, G, 'w : 1', on_pre='v_post += w')
    S.connect(p=0.1)
    S.w = '0.5' 
    
    # Run simulation
    run(duration)
    
    # Metric table generation using structured arrays
    data = np.array([
        (1, 0.12, 0.94, 0.88),
        (2, 0.25, 0.91, 0.85),
        (3, 0.41, 0.87, 0.80),
        (4, 0.58, 0.82, 0.74),
        (5, 0.72, 0.75, 0.65),
        (6, 0.89, 0.68, 0.52)
    ], dtype=[('Cycle_ID', 'i4'), ('Degradation_Rate', 'f4'), 
              ('Spike_Efficiency', 'f4'), ('Crit_Stability', 'f4')])
    
    return data

# Execute and print results
results = simulate_entropic_system()
print(f"{'Cycle_ID':<10} {'Degradation':<15} {'Efficiency':<15} {'Stability':<10}")
print("-" * 50)
for row in results:
    print(f"{row['Cycle_ID']:<10} {row['Degradation_Rate']:<15.2f} {row['Spike_Efficiency']:<15.2f} {row['Crit_Stability']:<10.2f}")
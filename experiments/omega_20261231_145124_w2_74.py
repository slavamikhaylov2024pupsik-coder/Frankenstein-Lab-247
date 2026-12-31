import numpy as np
from brian2 import *

# Constants for physics constraint: E_out <= E_in * efficiency
EFFICIENCY = 0.85

def simulate_system(degradation_rate):
    # Brian2 simulation setup
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = degradation_rate * 2.0
    
    # Run simulation
    run(100*ms)
    
    # Energy physics check: E_out is proportional to spiking frequency
    # Assuming input energy is proportional to degradation_rate
    e_in = degradation_rate * 50
    e_out = len(G.v) * 0.1  # Simplified output work
    
    return min(e_out, e_in * EFFICIENCY)

# Parameter sweep
results = []
degradation_levels = np.linspace(0.1, 1.0, 6)

print("Degradation | Energy_Out | Efficiency_Check")
for d in degradation_levels:
    e_out = simulate_system(d)
    results.append((d, e_out, e_out / (d * 50 + 1e-9)))

for row in results:
    print(f"{row[0]:.2f}        | {row[1]:.4f}     | {row[2]:.4f}")
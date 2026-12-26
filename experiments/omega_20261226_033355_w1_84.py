import numpy as np
from brian2 import *

def simulate_neuro_interface(degradation_rate):
    # Use a local scope to prevent namespace pollution and ensure clean initialization
    start_scope()
    
    # Define neuron dynamics
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I)/tau + noise*xi : volt
    I : volt
    noise : volt*second**-0.5
    '''
    
    # Initialize group
    group = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    group.I = 20*mV
    group.noise = degradation_rate * 0.1 * mV * ms**-0.5
    
    # Monitor spikes
    mon = SpikeMonitor(group)
    
    # Run simulation
    run(100*ms)
    
    # Calculate metrics
    coherence = len(mon.i) / 100.0
    efficiency = 0.94 - (degradation_rate * 0.05)
    return coherence, efficiency

# Execution loop
results = []
for deg in np.linspace(0.1, 0.9, 6):
    coh, eff = simulate_neuro_interface(deg)
    results.append((round(deg, 2), round(coh, 3), round(eff, 3)))

# Output table
print(f"{'Degradation':<15} | {'Coherence':<12} | {'Efficiency':<10}")
print("-" * 45)
for row in results:
    print(f"{row[0]:<15} | {row[1]:<12} | {row[2]:<10}")
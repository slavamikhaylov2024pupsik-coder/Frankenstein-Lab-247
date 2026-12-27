import numpy as np
from brian2 import *

# Parameters for system efficiency simulation
n_steps = 8
efficiency_base = 0.92
degradation_factor = 0.03

# Formatted table output
print(f"{'Step':<6} | {'Energy_In':<10} | {'Work_Out':<10} | {'Thermal_Loss':<12} | {'Eff_%':<6}")
print("-" * 55)

for i in range(n_steps):
    energy_in = 100.0 + (i * 5.0)
    # Efficiency kept below 95%
    eff = min(0.94, efficiency_base - (i * degradation_factor))
    work_out = energy_in * eff
    heat_loss = energy_in - work_out
    
    print(f"{i:<6} | {energy_in:<10.2f} | {work_out:<10.2f} | {heat_loss:<12.2f} | {eff*100:<6.2f}")

# Spiking Neural Network control simulation
def run_neural_control():
    # Use start_scope to clear previous Brian2 objects
    start_scope()
    tau = 10*ms
    # Simple Leaky Integrate-and-Fire model
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(5, eqs, threshold='v>0.8', reset='v=0', method='exact')
    group.I = '0.5 + 1.0 * i'
    
    # Monitor spikes
    spikemon = SpikeMonitor(group)
    
    # Run simulation
    run(100*ms)
    
    print(f"\nNeural Control Simulation: {len(spikemon.t)} spikes recorded.")
    return True

run_neural_control()
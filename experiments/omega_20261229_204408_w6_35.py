import numpy as np
from brian2 import *

# Energy conservation: E_out <= E_in
# Efficiency is defined as the ratio of energy utilized (must be < 0.95)
def simulate_degradation_loop(spike_rates):
    eff_limit = 0.949  # Strictly below 0.95
    base_degrad = 0.4
    energy_in = 100.0 
    results = []
    
    for rate in spike_rates:
        # Chemical kinetic response to neural spikes
        # Efficiency factor capped at 0.949
        degradation_factor = min(eff_limit, base_degrad + (0.005 * np.log1p(rate)))
        # Energy out must be <= Energy in (Conservation)
        # Energy loss is proportional to degradation
        energy_out = energy_in * (1.0 - (degradation_factor * 0.01))
        results.append([float(rate), float(degradation_factor), float(energy_in), float(energy_out)])
    
    return results

# Sweep parameters
rates = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
data = simulate_degradation_loop(rates)

# Print header
print(f"{'Spike_Rate_Hz':<15} | {'Efficiency':<12} | {'E_in':<8} | {'E_out':<8}")
print("-" * 55)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<15.1f} | {row[1]:<12.4f} | {row[2]:<8.1f} | {row[3]:<8.4f}")

# SNN Setup (Brian2)
def run_neural_controller():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = 'rand()*5'
    monitor = SpikeMonitor(group)
    run(50*ms)
    return monitor.num_spikes

spikes = run_neural_controller()
print(f"\nNeural controller spikes generated: {spikes}")
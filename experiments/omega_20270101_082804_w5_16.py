import numpy as np
from brian2 import *

# System Constants
E_IN = 5.0e-3 
MAX_EFFICIENCY = 0.95

def simulate_anpi_response(degradation_level):
    """
    Calculates energy output and threshold based on degradation.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    # Base efficiency factor
    base_eff = 0.85 * (1 - (0.02 * degradation_level))
    
    # Ensure efficiency is strictly less than 0.95
    eff = min(base_eff, MAX_EFFICIENCY - 0.01)
    
    e_out = E_IN * eff
    threshold = 0.5 - (0.05 * degradation_level)
    
    return e_out, threshold, eff

# Numerical sweep table generation
print(f"{'Degradation':<12} | {'E_out (J)':<12} | {'Threshold':<12} | {'Efficiency':<12}")
print("-" * 55)

results = []
for deg in np.linspace(0, 5, 6):
    e_out, thresh, eff = simulate_anpi_response(deg)
    results.append([deg, e_out, thresh, eff])
    print(f"{deg:<12.2f} | {e_out:<12.6f} | {thresh:<12.4f} | {eff:<12.4f}")

# SNN Architecture: Integrate-and-fire core for detection
def run_snn_simulation():
    start_scope()
    # Neuron group representing spatial map of polymer decay
    # dv/dt = (I - v) / tau
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    neurons = NeuronGroup(10, eqs, threshold='v > 0.5', reset='v = 0', method='euler')
    neurons.I = 'rand() * 2'
    
    # Monitor spikes
    spikes = SpikeMonitor(neurons)
    run(100*ms)
    return len(spikes.t)

spike_count = run_snn_simulation()
print("-" * 55)
print(f"Simulation complete. Operational Spike Count: {spike_count}")
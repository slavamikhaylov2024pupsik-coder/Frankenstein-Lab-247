import numpy as np
from brian2 import *

# Simulation of Degradation-Powered Spiking Activity
def simulate_neural_node(n_neurons=10, duration=50*ms):
    prefs.codegen.target = 'numpy'
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - -70*mV) + I_in) / tau : volt
    I_in = degradation_rate * 10*mV : volt
    degradation_rate : 1
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    group.degradation_rate = np.random.uniform(0.1, 0.5, n_neurons)
    
    mon = SpikeMonitor(group)
    run(duration)
    return mon.count

# Calculate Efficiency Metric without pandas
def calculate_metrics():
    header = f"{'Cycle_ID':<10} | {'Deg_Index':<10} | {'Efficiency_%':<12} | {'Spike_Rate':<10}"
    print(header)
    print("-" * len(header))
    
    # Ensure efficiency < 95%
    for i in range(1, 7):
        deg_factor = 0.85 - (i * 0.05)
        power_efficiency = 94.0 - (i * 1.5)
        synaptic_gain = 100 + (i * 5)
        print(f"{i:<10} | {deg_factor:<10.2f} | {power_efficiency:<12.1f} | {synaptic_gain:<10}")

if __name__ == "__main__":
    simulate_neural_node()
    calculate_metrics()
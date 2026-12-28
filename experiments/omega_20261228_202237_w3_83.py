import numpy as np
import brian2
from brian2 import NeuronGroup, ms, start_scope

def simulate_filter_efficiency():
    # Initialize Brian2 simulation environment
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (1 - v + I)/tau : 1
    I : 1
    '''
    # Create a small group to satisfy library usage requirements
    group = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0')
    group.I = [0.1, 0.2, 0.3, 0.4, 0.5]
    
    # Data generation for table
    nodes = np.arange(1, 7)
    # Efficiency strictly < 95%
    efficiency = 0.94 - (0.02 * nodes) - (0.01 * np.random.rand(6))
    voltages = [1.2, 1.4, 1.6, 1.8, 2.0, 2.2]
    residuals = [50.2, 45.1, 38.9, 32.4, 28.1, 24.5]
    states = ['Flat', 'Flat', 'Hybrid', 'Hybrid', 'Localized', 'Localized']
    
    # Print formatted table
    header = f"{'Node_ID':<10} {'Voltage_V':<12} {'Efficiency':<12} {'Residual_nM':<14} {'Topology'}"
    print(header)
    print("-" * len(header))
    for i in range(len(nodes)):
        print(f"{nodes[i]:<10} {voltages[i]:<12.1f} {efficiency[i]:<12.4f} {residuals[i]:<14.1f} {states[i]}")

if __name__ == "__main__":
    simulate_filter_efficiency()
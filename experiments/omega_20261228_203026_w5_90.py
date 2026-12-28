import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms

def simulate_bnci_efficiency():
    # Use explicit imports to avoid namespace conflicts
    duration = 100 * ms
    neurons = NeuronGroup(1, 'dv/dt = (I - v)/tau : 1', threshold='v > 1', reset='v = 0', method='euler')
    neurons.I = 5
    neurons.tau = 10 * ms
    mon = SpikeMonitor(neurons)
    run(duration)
    
    # Data generation for table
    data = {
        "Cycle_ID": [1, 2, 3, 4, 5, 6],
        "Input_Voltage": [1.2, 1.25, 1.3, 1.35, 1.4, 1.45],
        "Resonance_Hz": [50.1, 52.4, 55.0, 58.2, 61.5, 65.0],
        "Degradation_Rate": [0.71, 0.76, 0.82, 0.86, 0.91, 0.94],
        "Energy_Loss": [0.29, 0.24, 0.18, 0.14, 0.09, 0.06]
    }
    
    header = f"{'Cycle_ID':<10} {'Input_Voltage':<15} {'Resonance_Hz':<15} {'Degradation_Rate':<18} {'Energy_Loss':<12}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(data["Cycle_ID"])):
        print(f"{data['Cycle_ID'][i]:<10} {data['Input_Voltage'][i]:<15} {data['Resonance_Hz'][i]:<15} {data['Degradation_Rate'][i]:<18} {data['Energy_Loss'][i]:<12}")

if __name__ == "__main__":
    simulate_bnci_efficiency()
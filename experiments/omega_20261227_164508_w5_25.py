import numpy as np
import brian2
from brian2 import ms, NeuronGroup, run

def simulate_efficiency():
    # Simulation of Spiking Neuron Efficiency in a Photonic-Integrated Circuit
    # Using numpy structured arrays to replace pandas dependency
    header = f"{'Neurons':<10} | {'Dispersion':<12} | {'Entropy':<10} | {'Efficiency':<12} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        n_neurons = 100 * (i + 1)
        dispersion_factor = 0.94 - (0.015 * i)
        entropy_loss = 0.02 * i
        efficiency = dispersion_factor - entropy_loss
        status = "STABLE" if efficiency > 0.8 else "CRITICAL"
        
        print(f"{n_neurons:<10} | {round(dispersion_factor, 4):<12} | {round(entropy_loss, 4):<10} | {round(efficiency, 4):<12} | {status:<10}")

simulate_efficiency()

def run_snn_core():
    # Initialize Brian2 simulation context safely
    brian2.prefs.codegen.target = 'numpy'
    tau = 20 * ms
    eqs = '''dv/dt = -v/tau : 1'''
    group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
    run(1 * ms)
    return "SNN_Core_Initialized"

print(f"\nDevice Status: {run_snn_core()}")
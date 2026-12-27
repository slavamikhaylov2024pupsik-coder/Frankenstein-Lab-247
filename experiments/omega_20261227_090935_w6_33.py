import numpy as np
from brian2 import *

def simulate_bcsf():
    # Reset Brian2 scope to ensure clean execution
    start_scope()
    
    # Spiking Neural Network to simulate electrochemical potential pulses
    tau = 10*ms
    eqs = 'dv/dt = (1-v)/tau : 1'
    neurons = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='exact')
    mon = SpikeMonitor(neurons)
    run(100*ms)
    
    # Constants for PFOA degradation simulation
    concentration_pfoa = 100.0
    efficiency_factor = 0.88
    
    # Degradation kinetics calculation
    time_points = np.arange(0, 6)
    degradation_rate = [concentration_pfoa * (efficiency_factor**t) for t in time_points]
    
    # Manual table formatting
    header = f"{'Hour':<6} | {'PFOA_Conc':<12} | {'Spike_Freq':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    # Calculate spike frequency based on monitor data
    spike_count = len(mon.t)
    
    for t in time_points:
        conc = round(degradation_rate[t], 2)
        freq = spike_count
        eff = round(1 - (conc/concentration_pfoa), 2)
        print(f"{t:<6} | {conc:<12} | {freq:<12} | {eff:<10}")

if __name__ == "__main__":
    simulate_bcsf()
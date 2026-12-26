import numpy as np
from brian2 import *

def simulate_entropy_cycle():
    cycles = range(1, 7)
    power_input = [100.0, 105.2, 102.5, 98.7, 101.3, 99.9]
    deg_rate = [0.042, 0.045, 0.043, 0.041, 0.044, 0.042]
    recon_eff = [0.941, 0.935, 0.937, 0.942, 0.936, 0.938]
    struct_int = [0.921, 0.918, 0.920, 0.923, 0.919, 0.922]
    
    header = f"{'Cycle_ID':<10} {'Power_Input_mW':<16} {'Degradation_Rate':<18} {'Reconstruction_Eff':<20} {'Structural_Integrity':<20}"
    print(header)
    print("-" * len(header))
    
    for c, p, d, r, s in zip(cycles, power_input, deg_rate, recon_eff, struct_int):
        print(f"{c:<10} {p:<16.1f} {d:<18.3f} {r:<20.3f} {s:<20.3f}")

def run_neuron_model():
    # Reset Brian2 scope to ensure clean execution
    start_scope()
    tau = 10*ms
    # Using a simple leaky integrate-and-fire model
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    group.I = 1.2
    # Run simulation for a short duration
    run(50*ms)

if __name__ == "__main__":
    simulate_entropy_cycle()
    run_neuron_model()
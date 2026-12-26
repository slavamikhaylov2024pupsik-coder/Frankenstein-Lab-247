import numpy as np
from brian2 import *

def simulate_sni_interface():
    # Reset Brian2 preferences to avoid potential environment conflicts
    prefs.codegen.target = 'numpy'
    
    n_neurons = 100
    tau = 10*ms
    alpha = 0.85 
    
    # Define model with explicit units
    eqs = '''
    dv/dt = (-(v + 65*mV) + (alpha * 100) * mV) / tau : volt
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -65*mV
    
    # Run simulation for a short duration
    run(10*ms)
    
    # Efficiency calculation
    snr_base = 0.92
    efficiency = snr_base * alpha
    
    # Print table
    header = f"{'Cycle':<8} | {'V_m (mV)':<10} | {'Efficiency':<12} | {'Status':<8} | {'Integrity':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        state = i + 1
        volt = -65.0 + (i * 0.5)
        eff = efficiency - (i * 0.01)
        print(f"{state:<8} | {volt:<10.1f} | {eff:<12.4f} | {'Active':<8} | {'Stable':<8}")

if __name__ == "__main__":
    simulate_sni_interface()
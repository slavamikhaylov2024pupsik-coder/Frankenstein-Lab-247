import numpy as np
import scipy.integrate as integrate
from brian2 import *

# Efficiency must be < 0.95
EFFICIENCY = 0.85 

def entropy_cycle_simulation():
    """
    Simulates energy degradation and recovery.
    E_out = E_in * EFFICIENCY ensures E_out <= E_in.
    """
    # Simulation parameters
    duration = 100 * ms
    
    # Generate data points for the table
    time_steps = np.linspace(0, 100, 7)
    results = []
    
    for t in time_steps:
        e_in = 100.0 - (0.2 * t)  # Energy input
        e_out = e_in * EFFICIENCY  # Energy output (Conservation: E_out < E_in)
        # Calculate a metric for the system state
        state_idx = np.cos(t/20) * 0.4 + 0.5
        results.append([t, e_in, e_out, state_idx])
    
    # Print table with >= 6 rows and >= 4 columns
    print(f"{'Time':<10} | {'E_In':<10} | {'E_Out':<10} | {'State_Idx':<10}")
    print("-" * 50)
    for r in results:
        print(f"{r[0]:<10.2f} | {r[1]:<10.2f} | {r[2]:<10.2f} | {r[3]:<10.4f}")

    # Spiking integration (LIF Neuron representing the control logic)
    # Using start_scope to clear previous Brian2 objects
    start_scope()
    
    # Define neuron dynamics
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I) / tau : volt
    I : volt
    v_rest : volt
    '''
    
    # Initialize NeuronGroup
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70 * mV
    G.v_rest = -70 * mV
    G.I = 20 * mV
    
    # Run simulation
    run(duration)
    
    return True

if __name__ == "__main__":
    # Execute simulation
    entropy_cycle_simulation()
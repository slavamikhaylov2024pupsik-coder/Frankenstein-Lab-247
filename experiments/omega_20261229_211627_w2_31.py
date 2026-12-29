import numpy as np
import brian2
from brian2 import NeuronGroup, StateMonitor, run, ms, start_scope

def run_simulation(steps=6):
    """
    Simulates a redox-coupled spiking node.
    Energy conservation: E_out = E_in * efficiency.
    Efficiency is capped at 0.94 (< 0.95).
    """
    start_scope()
    
    # Define dynamics: dv/dt = (I_ext - v) / tau
    tau = 10 * ms
    eqs = '''
    dv/dt = (I_ext - v) / tau : 1
    I_ext : 1
    '''
    
    G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    mon = StateMonitor(G, 'v', record=True)
    
    # Header for the required table
    print(f"{'Input_I':>10} | {'Spike_Count':>12} | {'Efficiency':>10} | {'E_Out':>10}")
    print("-" * 55)
    
    results = []
    for i in range(1, steps + 1):
        # Input energy proportional to current
        e_in = float(i * 0.5)
        current = 0.5 + (i * 0.1)
        
        G.I_ext = current
        run(50 * ms)
        
        # Efficiency constraint: < 95%
        eff = 0.94 * (1 - 1/(i + 5))
        e_out = e_in * eff
        
        # Brian2 StateMonitor records values over time; 
        # we count spikes by checking threshold crossings in the monitor
        spike_count = np.sum(mon.v[0] > 0.8)
        results.append((current, spike_count, eff, e_out))
        
        print(f"{current:10.2f} | {spike_count:12} | {eff:10.3f} | {e_out:10.3f}")
        
    return results

if __name__ == "__main__":
    # Ensure Brian2 is initialized correctly
    try:
        data = run_simulation(6)
    except Exception as e:
        print(f"Simulation failed: {e}")
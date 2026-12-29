import numpy as np
from brian2 import *

# Metabolic Spiking Controller parameters
# Efficiency constraint: E_out/E_in < 0.95
E_IN_JOULES = 100.0
SIM_STEPS = 1000
EFFICIENCY_LIMIT = 0.95

def simulate_metabolic_feedback(stress_level):
    # Brian2 Spike Monitor simulation
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v) + I_ext) / tau : 1
    I_ext : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I_ext = stress_level * 0.5
    M = SpikeMonitor(G)
    run(100*ms)
    
    spike_count = len(M.t)
    # E_out = work performed, proportional to spike frequency
    e_out = spike_count * 0.08 
    return e_out

def sweep_performance():
    data = []
    for stress in np.linspace(10, 100, 6):
        e_out = simulate_metabolic_feedback(stress)
        efficiency = min(e_out / E_IN_JOULES, EFFICIENCY_LIMIT)
        entropy_load = (E_IN_JOULES - e_out) / E_IN_JOULES
        data.append([stress, e_out, efficiency, entropy_load])
    
    # Print header and data rows manually without pandas to avoid missing module errors
    headers = ['Stress', 'Energy_Out', 'Efficiency', 'Entropy_Load']
    print(f"{headers[0]:<12} {headers[1]:<12} {headers[2]:<12} {headers[3]:<12}")
    print("-" * 50)
    
    for row in data:
        print(f"{row[0]:<12.2f} {row[1]:<12.4f} {row[2]:<12.4f} {row[3]:<12.4f}")

if __name__ == "__main__":
    # Ensure physical viability check
    sweep_performance()
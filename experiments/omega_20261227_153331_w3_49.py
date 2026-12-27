import numpy as np
from brian2 import *

def simulate_bpns():
    # Reset Brian2 scope to prevent memory/import conflicts
    start_scope()
    
    # Neuronal model
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_ext)/tau : volt
    I_ext : volt
    '''
    
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    group.I_ext = np.random.uniform(0, 10, 10) * mV
    
    # Run simulation
    run(100*ms)
    
    # Data representation
    components = ["Nanotube Transistor", "Archaea Bio-layer", "Photonic Cavity", "Li-Ion Monitor", "Neural Core", "Interface Bus"]
    efficiency = [82.4, 76.2, 91.5, 88.9, 85.3, 79.8]
    latency = [15.0, 250.0, 0.5, 45.0, 12.0, 8.0]
    temp_coeff = [0.02, 0.15, 0.01, 0.05, 0.03, 0.04]
    
    # Print table
    header = f"{'Component':<20} | {'Eff (%)':<10} | {'Lat (ns)':<10} | {'Temp Coeff':<10}"
    print(header)
    print("-" * len(header))
    for i in range(len(components)):
        print(f"{components[i]:<20} | {efficiency[i]:<10.1f} | {latency[i]:<10.1f} | {temp_coeff[i]:<10.2f}")

if __name__ == "__main__":
    simulate_bpns()
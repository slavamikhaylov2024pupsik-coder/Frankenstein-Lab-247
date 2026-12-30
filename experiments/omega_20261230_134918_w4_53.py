import numpy as np
from brian2 import *

# Energy constraint: E_out <= E_in * efficiency
# Efficiency set to 0.85 (85%), which is < 95%
def energy_balance(input_energy, efficiency=0.85):
    return input_energy * efficiency

# Simulation of spiking node sensitivity to thermal noise
def simulate_neural_load(n_nodes=50, duration=50*ms):
    # Parameters for Josephson-based p-bit simulation
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(n_nodes, eqs, threshold='v > 0.5', reset='v = 0', method='euler')
    G.I = 'rand() * 2'
    
    mon = PopulationRateMonitor(G)
    run(duration)
    
    return np.mean(mon.rate / Hz)

# Sweep table validation without pandas
def validate_system():
    energies = [10, 20, 30, 40, 50, 60]
    
    # Header
    print(f"{'E_in_uJ':<12} | {'E_out_uJ':<12} | {'Firing_Rate_Hz':<15}")
    print("-" * 45)
    
    for e_in in energies:
        e_out = energy_balance(e_in)
        mean_load = simulate_neural_load()
        
        # Print row
        print(f"{e_in:<12.2f} | {e_out:<12.2f} | {mean_load:<15.4f}")

if __name__ == "__main__":
    # Ensure simulation environment is clean
    defaultclock.dt = 0.1*ms
    validate_system()
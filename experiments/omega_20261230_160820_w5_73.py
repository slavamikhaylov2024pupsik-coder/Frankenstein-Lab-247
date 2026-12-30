import numpy as np
from brian2 import *

# Constants & Physics
E_IN = 1000.0  # Joules
EFFICIENCY_LIMIT = 0.95
TOPO_CONSTANT = 0.618

def simulate_bma_efficiency(lattice_defects, learning_rate):
    # E_out = E_in * eta * (1 - entropy_loss)
    # Entropy loss modeled via non-Hermitian skin effect decay
    entropy_loss = np.exp(-TOPO_CONSTANT * lattice_defects)
    raw_efficiency = 0.94 - (0.1 * learning_rate)
    e_out = E_IN * raw_efficiency * (1 - entropy_loss)
    # Enforce energy conservation and efficiency cap
    return min(e_out, E_IN * EFFICIENCY_LIMIT)

def run_sweep():
    # Replaced pandas with standard list-based formatting
    defects = np.linspace(0.1, 2.0, 6)
    l_rate = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25]
    
    header = f"{'Defect_Density':<16} | {'Learning_Rate':<14} | {'E_Out_J':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        e_out = simulate_bma_efficiency(defects[i], l_rate[i])
        eff = e_out / E_IN
        print(f"{round(defects[i], 3):<16} | {l_rate[i]:<14} | {round(e_out, 4):<10} | {round(eff, 4):<10}")

# Brian2 Spiking Neuron Logic for Pulse Regulation
def run_neuron_sim():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (v0 - v)/tau : 1
    v0 : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='exact')
    G.v0 = 'rand()'
    M = SpikeMonitor(G)
    run(100*ms)
    return M.num_spikes

# Execution
print("--- NUMERICAL SWEEP TABLE ---")
run_sweep()
print(f"\nNeuron Spike Activity: {run_neuron_sim()} spikes recorded.")
import numpy as np
from brian2 import *

def run_snn_controller():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = [0.5, 0.7, 0.8, 0.6, 0.9, 0.4]
    M = SpikeMonitor(G)
    run(100*ms)
    return np.array(M.count)

def calculate_system_metrics():
    time_steps = np.arange(6)
    plastic_degradation = np.linspace(0.1, 0.9, 6) 
    stiffness = 1 - np.exp(-2 * plastic_degradation) 
    energy_efficiency = 0.94 - (plastic_degradation * 0.05) 
    spike_counts = run_snn_controller()
    
    return time_steps, plastic_degradation, stiffness, energy_efficiency, spike_counts

time, deg, stiff, eff, spikes = calculate_system_metrics()

print(f"{'Cycle':<8} | {'Degradation':<12} | {'Stiffness':<10} | {'Efficiency':<10} | {'Spikes':<6}")
print("-" * 60)
for i in range(6):
    print(f"{int(time[i]):<8} | {deg[i]:<12.2f} | {stiff[i]:<10.2f} | {eff[i]:<10.2f} | {spikes[i]:<6}")

smiles = "C=CC(=O)NCC(=O)C=C"
print(f"\nCore Polymer Linker SMILES: {smiles}")
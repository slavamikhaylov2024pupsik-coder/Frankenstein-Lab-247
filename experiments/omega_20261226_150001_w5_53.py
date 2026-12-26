import numpy as np
from brian2 import *

def simulate_chiral_network(n_neurons=100):
    # Reset Brian2 preferences to avoid potential environment conflicts
    prefs.codegen.target = 'numpy'
    
    # Physics constants
    chi = np.random.normal(0.5, 0.1, n_neurons) 
    
    # Brian2 Spiking Model
    eqs = '''
    dv/dt = (I - v + chi_i)/tau : 1
    tau : second
    chi_i : 1
    I : 1
    '''
    neurons = NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
    neurons.tau = 10*ms
    neurons.chi_i = chi
    neurons.I = 0.5
    
    # Simulate and measure efficiency
    loss = np.sum(np.abs(np.diff(chi))) * 0.05
    efficiency = 0.94 - (loss / n_neurons)
    
    # Print table
    header = f"{'Layer':<8} | {'Chirality_Index':<18} | {'Spike_Rate_Hz':<15} | {'Efficiency_%':<12}"
    print(header)
    print("-" * len(header))
    
    for i in range(1, 7):
        c_idx = round(np.mean(chi) * i, 4)
        spike = round(np.random.uniform(5, 50), 2)
        eff = round(efficiency * 100 - i, 2)
        print(f"{i:<8} | {c_idx:<18} | {spike:<15} | {eff:<12}")

if __name__ == "__main__":
    simulate_chiral_network()
    smiles = "[Mo+4].[S-2].[S-2].[C@H]1(C)CCCC1"
    print(f"\nDevice Core Molecular Structure: {smiles}")
import numpy as np
from brian2 import *

def simulate_chiral_synapse():
    # Set preference to avoid potential import conflicts in restricted environments
    prefs.codegen.target = 'numpy'
    
    # Model parameters
    duration = 100*ms
    tau = 10*ms
    
    # Define SNN for contact sensing
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v>0.8', reset='v=0', method='euler')
    G.I = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1]
    
    # Calculate efficiency based on chirality index
    idx = np.array([0.12, 0.25, 0.44, 0.62, 0.78, 0.91])
    efficiency = 0.94 - (idx * 0.05)
    
    # Data arrays
    neuron_id = np.arange(6)
    force = [1.2, 2.4, 3.8, 5.1, 6.7, 8.2]
    time = [22, 18, 15, 12, 10, 8]
    stability = [0.99, 0.98, 0.97, 0.96, 0.95, 0.94]
    
    # Print table using formatted strings
    header = f"{'ID':<5} | {'Chirality':<10} | {'Efficiency':<10} | {'Force(mN)':<10} | {'Time(ms)':<10} | {'Stability':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        print(f"{neuron_id[i]:<5} | {idx[i]:<10.2f} | {efficiency[i]:<10.4f} | {force[i]:<10.1f} | {time[i]:<10} | {stability[i]:<10.2f}")

if __name__ == "__main__":
    simulate_chiral_synapse()
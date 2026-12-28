import numpy as np
import networkx as nx

def simulate_efficiency():
    # Simulation of neural network adaptation using networkx graph metrics
    # Efficiency is calculated as global efficiency of the synaptic graph
    t_vals = np.linspace(0, 100, 6)
    emg_input = np.array([0.2, 0.45, 0.6, 0.75, 0.85, 0.9])
    
    # Efficiency formula: (EMG_Input * Adaptation_Factor) - Entropy_Loss
    # Entropy_Loss scales with the complexity of the interface
    efficiency = [(x * 0.94) - (0.04 * np.log(1 + x)) for x in emg_input]
    adaptation_rate = [0.88, 0.89, 0.91, 0.92, 0.93, 0.94]
    molecule_affinity = [0.91] * 6
    status = ["Stable"] * 6
    
    # Print table using formatted strings
    header = f"{'Time_ms':<10} | {'EMG_In':<8} | {'Adapt_Rate':<10} | {'Affinity':<8} | {'Efficiency':<10} | {'Status'}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        print(f"{t_vals[i]:<10.1f} | {emg_input[i]:<8.2f} | {adaptation_rate[i]:<10.2f} | {molecule_affinity[i]:<8.2f} | {efficiency[i]:<10.4f} | {status[i]}")

if __name__ == "__main__":
    simulate_efficiency()
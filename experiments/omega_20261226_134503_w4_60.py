import numpy as np
import networkx as nx

def simulate_neural_aperture():
    # Parameters
    n_steps = 6
    
    # Simulation of energy states and entropy rejection
    states = np.linspace(0.1, 0.9, n_steps)
    aperture_widths = np.linspace(2.5, 5.0, n_steps)
    # Efficiency kept < 95% (0.94 max)
    efficiencies = [0.94 - (s * 0.12) for s in states]
    phase_shifts = [0.12, 0.25, 0.38, 0.51, 0.64, 0.77]
    spike_rates = [12, 24, 36, 48, 60, 72]
    reliability = [0.94, 0.93, 0.91, 0.89, 0.85, 0.80]
    
    # Use networkx to represent state connectivity
    G = nx.path_graph(n_steps)
    
    # Print table
    header = f"{'Entropy':<10} | {'Width(mm)':<10} | {'Energy':<10} | {'Phase':<10} | {'Hz':<5} | {'Reliability':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_steps):
        print(f"{states[i]:<10.2f} | {aperture_widths[i]:<10.2f} | {efficiencies[i]:<10.3f} | "
              f"{phase_shifts[i]:<10.2f} | {spike_rates[i]:<5} | {reliability[i]:<10.2f}")

if __name__ == "__main__":
    simulate_neural_aperture()
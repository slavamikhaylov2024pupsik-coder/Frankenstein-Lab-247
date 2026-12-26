import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'

def simulate_ddnr_cycle(n_neurons=100, degradation_rate=0.02):
    time = np.linspace(0, 100, 10)
    weights = 0.8 * np.exp(-degradation_rate * time)
    accuracy = 1.0 - (weights * 0.15)
    
    time_steps = np.arange(1, 11)
    poly_deg = np.round(1 - np.exp(-degradation_rate * time), 3)
    syn_noise = np.round(weights * 0.2, 3)
    sys_eff = np.round(accuracy * 100, 2)
    spike_rate = np.round(50 * (1 - weights), 1)
    
    header = f"{'Time':<10} | {'Degradation':<12} | {'Noise':<8} | {'Efficiency':<10} | {'Spike Rate'}"
    print(header)
    print("-" * len(header))
    for i in range(10):
        print(f"{time_steps[i]:<10} | {poly_deg[i]:<12} | {syn_noise[i]:<8} | {sys_eff[i]:<10} | {spike_rate[i]}")

if __name__ == "__main__":
    simulate_ddnr_cycle()
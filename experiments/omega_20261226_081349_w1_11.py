import numpy as np

def simulate_system():
    # Parameters
    n_neurons = 100
    degradation_rate = 0.05
    efficiency = 0.82
    
    # Simulation logic using numpy
    cycles = np.arange(1, 7)
    power_out = 100 * (efficiency ** cycles)
    entropy_gain = 100 - power_out
    deg_rate = degradation_rate * cycles
    
    # Print table
    header = f"{'Cycle':<8} | {'Power_W':<10} | {'Deg_Rate':<10} | {'Entropy_J':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(cycles)):
        print(f"{cycles[i]:<8} | {power_out[i]:<10.2f} | {deg_rate[i]:<10.3f} | {entropy_gain[i]:<10.2f}")

if __name__ == "__main__":
    simulate_system()
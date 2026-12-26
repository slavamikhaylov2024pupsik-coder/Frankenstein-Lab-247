import numpy as np
import scipy as sp

def simulate_device():
    # Parameters
    n_neurons = 10
    
    # Efficiency calculation (simulated transduction loss < 95%)
    base_eff = 0.85
    
    cycle_id = [1, 2, 3, 4, 5, 6]
    flux = [0.12, 0.25, 0.44, 0.67, 0.81, 0.92]
    spin = [0.88, 0.82, 0.75, 0.69, 0.62, 0.55]
    bio = [0.91, 0.90, 0.89, 0.88, 0.87, 0.86]
    eff = [base_eff - (i * 0.01) for i in range(6)]
    
    # Print table using standard formatting
    header = f"{'Cycle_ID':<10} | {'Flux':<10} | {'Spin_Prob':<10} | {'Bio_Ratio':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{cycle_id[i]:<10} | {flux[i]:<10.2f} | {spin[i]:<10.2f} | {bio[i]:<10.2f} | {eff[i]:<10.4f}")

if __name__ == "__main__":
    simulate_device()
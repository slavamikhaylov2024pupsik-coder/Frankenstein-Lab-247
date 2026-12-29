import numpy as np
from scipy.stats import entropy

# Energy conservation parameters
EFFICIENCY = 0.92  # Must be < 0.95
INPUT_ENERGY = 1.0

def run_simulation(noise_levels):
    data = []
    for n in noise_levels:
        # Energy conservation: E_out <= E_in * efficiency
        e_out = INPUT_ENERGY * EFFICIENCY * (1.0 - (n * 0.1))
        
        # Simulation logic using numpy/scipy
        efficiency_ratio = e_out / INPUT_ENERGY
        
        # Calculate spike rate proxy using sigmoid
        spike_rate = 1.0 / (1.0 + np.exp(-(n - 0.5)))
        
        # Entropy calculation
        entropy_val = entropy([n, 1.0 - n]) if 0 < n < 1 else 0.0
        
        data.append([
            round(n, 2), 
            round(INPUT_ENERGY, 2), 
            round(e_out, 4), 
            round(spike_rate, 4), 
            round(efficiency_ratio, 4),
            round(entropy_val, 4)
        ])
    return data

# Generate 6 rows of data
noise_sweep = np.linspace(0.1, 0.9, 6)
results = run_simulation(noise_sweep)

# Print header
print(f"{'Noise':<8} | {'E_In':<8} | {'E_Out':<8} | {'Spikes':<8} | {'Ratio':<8} | {'Entropy':<8}")
print("-" * 65)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<8.2f} | {row[1]:<8.2f} | {row[2]:<8.4f} | {row[3]:<8.4f} | {row[4]:<8.4f} | {row[5]:<8.4f}")
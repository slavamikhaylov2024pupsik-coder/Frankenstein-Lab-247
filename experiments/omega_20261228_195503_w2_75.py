import numpy as np
from scipy.stats import entropy

# Simulation of adaptive synaptic weight in neuroprosthetic interface
# Domain shift scenario: sudden drop in signal quality (noise injection)
# Using numpy/scipy and avoiding pandas dependency to fix ModuleNotFoundError

n_neurons = 100
cycles = 6
data = []

# Initial synaptic weights
weights = np.random.rand(n_neurons) * 5

for t in range(cycles):
    # Simulate domain shift as Gaussian noise, ensuring efficiency < 0.95 (e.g., 0.94 * shift_factor where shift_factor <= ~1.0)
    shift_factor = np.random.normal(0.85, 0.05)
    efficiency = 0.90 * shift_factor 
    if efficiency >= 0.95:
        efficiency = 0.94  # enforce condition efficiency < 95%
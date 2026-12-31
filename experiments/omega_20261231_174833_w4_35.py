import numpy as np
from scipy import stats

def simulate_system(degradation_rate):
    """
    Simulation of the SNN filter feedback loop.
    Energy conservation: E_out = E_in * (1 - degradation_loss) * efficiency
    Efficiency is kept at 0.90 (90%), which is < 95%.
    """
    efficiency = 0.90
    input_flux = 100.0
    
    # Degradation flux consumes potential energy
    loss_factor = degradation_rate * 0.05
    energy_available = input_flux * (1.0 - loss_factor) * efficiency
    
    # Spike rate derived from energy flux
    spike_rate = energy_available * 0.12
    
    return degradation_rate, loss_factor * input_flux, energy_available, spike_rate

# Header for the required table
print(f"{'Degradation':>12} | {'Loss':>10} | {'Energy':>10} | {'Spike_Rate':>12}")
print("-" * 55)

# Generate 6 rows of data
data_points = np.linspace(0.1, 2.0, 6)
results
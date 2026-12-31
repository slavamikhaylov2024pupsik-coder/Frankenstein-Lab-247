import numpy as np
import pandas as pd
from brian2 import *

# Constant: Energy efficiency limit
EFFICIENCY_LIMIT = 0.95

def simulate_sensing_efficiency(n_samples=6):
    """
    Simulation of the transducer interface mapping microplastic binding
    to spiking frequency (Hz). Energy conservation: Output <= Input.
    """
    # Parameters
    energy_in = np.linspace(1e-9, 1e-8, n_samples)  # Joules per capture event
    binding_affinity = np.random.uniform(0.7, 0.9, n_samples)
    
    # Calculate output energy with constraint
    energy_out = energy_in * binding_affinity * EFFICIENCY_LIMIT
    
    # Spike frequency calculation (I&F model proxy)
    spiking_freq = (energy_out / 1e-12) 
    
    data = {
        "Input_Energy_J": energy_in,
        "Efficiency": binding_affinity * EFFICIENCY_LIMIT,
        "Output_Energy_J": energy_out,
        "Spike_Rate_Hz": spiking_freq
    }
    
    return pd.DataFrame(data)

def validate_physics():
    # Simple check for Energy Conservation Law
    results = simulate_sensing_efficiency()
    
    # Validation logic
    assert all(results["Output_Energy_J"] <= results["Input_Energy_J"]), "Violation of 1st Law"
    assert all(results["Efficiency"] < EFFICIENCY_LIMIT + 1e-9), "Violation of Efficiency constraint"
    
    print(results.to_string(index=False))

if __name__ == "__main__":
    validate_physics()
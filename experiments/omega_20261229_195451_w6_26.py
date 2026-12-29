import numpy as np
import pandas as pd
from brian2 import *

# Constants
DEGRADATION_RATE_CONSTANT = 0.05
PHOTOSENSITIVITY_EFFICIENCY = 0.85
NEURON_THRESHOLD = 1.0 * volt

def simulate_paradox_engine(steps=6):
    # Energy modeling: E_out = E_in * efficiency, where E_in is decay energy
    results = []
    for i in range(1, steps + 1):
        # Simulation of degradation feeding the network
        decay_energy = 100 * np.exp(-DEGRADATION_RATE_CONSTANT * i)
        harvested_energy = decay_energy * PHOTOSENSITIVITY_EFFICIENCY
        
        # Neural response simulation
        input_current = harvested_energy * 0.01
        
        # Energy conservation check
        if harvested_energy > decay_energy:
            harvested_energy = decay_energy
            
        results.append({
            "Time_Step": i,
            "Degradation_Energy": round(decay_energy, 4),
            "Harvested_Energy": round(harvested_energy, 4),
            "Neural_Input_V": round(input_current, 4),
            "System_Efficiency": round(harvested_energy/100, 4)
        })
    return pd.DataFrame(results)

# Execute
df = simulate_paradox_engine()
print(df.to_string(index=False))

# Validation: Energy Conservation Law (E_out <= E_in)
assert all(df["Harvested_Energy"] <= df["Degradation_Energy"] + 1e-9)
# Validation: Efficiency Constraint (eff < 0.95)
assert all(df["System_Efficiency"] < 0.95)
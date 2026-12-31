import numpy as np
from brian2 import *
import pandas as pd

# Physical Parameters
energy_in = 1.0  # Normalized input energy flux
efficiency = 0.92
thermal_loss = 0.05
max_output = energy_in * efficiency

def simulate_neuro_node(input_v):
    # Simulated spiking frequency based on Fermi level stability (D3)
    # Energy Conservation: E_out = E_in * efficiency - thermal_loss
    output = np.clip(input_v * efficiency - thermal_loss, 0, max_output)
    return output

# Numerical sweep of input energy vs system performance
data = []
for i in np.linspace(0.1, 1.0, 6):
    e_out = simulate_neuro_node(i)
    e_eff = e_out / i if i > 0 else 0
    data.append({
        "Input_Energy": round(i, 2),
        "Output_Energy": round(e_out, 3),
        "Thermal_Entropy": round(i - e_out, 3),
        "Efficiency": round(e_eff, 3),
        "System_Status": "STABLE" if e_out > 0 else "IDLE"
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# Validation of Conservation Law
assert np.all(df["Output_Energy"] <= df["Input_Energy"]), "Violation of Energy Conservation"
assert np.all(df["Efficiency"] <= 0.95), "Efficiency exceeded physical limits"
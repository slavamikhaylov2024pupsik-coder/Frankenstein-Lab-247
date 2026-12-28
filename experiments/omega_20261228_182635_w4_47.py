import numpy as np
import pandas as pd

def simulate_detection(pollutant_concentration_ppm):
    # Model: Spike rate proportional to chemical interaction energy
    # Efficiency is simulated as 1 - error (noise/interference)
    base_efficiency = 0.82 
    efficiency = base_efficiency + (0.12 * np.log1p(pollutant_concentration_ppm) / 10)
    return min(efficiency, 0.949)

# Define concentrations
concentrations = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0]

# Prepare data for table
data = []
for c in concentrations:
    eff = simulate_detection(c)
    spike_rate = round(eff * 100, 2)
    data.append([c, round(eff, 4), spike_rate])

# Create and print DataFrame
df = pd.DataFrame(data, columns=['Conc_PPM', 'Efficiency', 'Spike_Rate_Hz'])
print(df.to_string(index=False))

# SMILES representation of the polymer linker
smiles_linker = "C(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)CCO"
print(f"\nSMILES for Surface Functionalization: {smiles_linker}")
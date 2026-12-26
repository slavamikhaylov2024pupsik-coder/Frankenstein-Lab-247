import numpy as np
import pandas as pd
from brian2 import *

# Constants for the degradation-powered spiking neuron
# Degradation increases conductivity (G) over time
time_steps = 100
degradation_rate = 0.05
G_base = 0.01 

def simulate_system():
    results = []
    for t in range(time_steps):
        # Efficiency = ratio of signal transduction vs degradation entropy
        # As degradation increases, efficiency drops due to structural loss
        efficiency = 0.94 * (1 - (t * degradation_rate / time_steps))
        signal = np.random.normal(0.5, 0.1) * (1 + t * degradation_rate)
        results.append([t, round(signal, 3), round(efficiency, 4), "ACTIVE_DECAY"])
    return results

data = simulate_system()
df = pd.DataFrame(data, columns=['Time_Unit', 'Signal_Amp', 'Efficiency', 'State'])

# Print table with constraints
print(df.iloc[::20].to_string(index=False))

# SMILES representation of the polymer interface unit
# PS degradation site
smiles_unit = "CC(c1ccccc1)C(c2ccccc2)CC" 
print(f"\nSMILES: {smiles_unit}")
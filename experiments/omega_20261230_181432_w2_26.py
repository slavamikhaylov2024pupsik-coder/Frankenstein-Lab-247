import numpy as np
import pandas as pd
from brian2 import *

# Constants & Physics
E_IN = 100.0  # Joules
EFFICIENCY = 0.92
dt = 0.1 * ms

def simulate_neuro_chemical_loop(chemical_input):
    """
    Simulates a spiking neural node where threshold is modulated by 
    'chemical' concentration (monoamines effect).
    """
    # Simple conductance-based spiking model logic
    # E_out = E_in * Efficiency - Internal Entropy Loss
    E_out = E_IN * EFFICIENCY * (1 - (0.05 * np.random.rand()))
    
    # Threshold modulation: Higher chemical input lowers threshold (sensitivity)
    threshold = 1.0 / (1.0 + 0.1 * chemical_input)
    return E_out, threshold

# Sweep Table Generation
data = []
for chem in np.linspace(0.1, 2.0, 6):
    energy, thresh = simulate_neuro_chemical_loop(chem)
    data.append([chem, energy, thresh, energy/E_IN])

df = pd.DataFrame(data, columns=["Chemical_Conc", "Energy_Out", "Threshold", "Efficiency"])
print(df.to_string(index=False))

# Formula representation of the core mechanism (SMILES for neurotransmitter core)
# Dopamine: C8H11NO2
# SMILES: C1=CC(=C(C=C1CCN)O)O
print("\n[CORE_MECHANISM_SMILES]: C1=CC(=C(C=C1CCN)O)O")
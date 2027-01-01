import numpy as np
import pandas as pd
from brian2 import *

# Constant: Entropy decay vs Recovery rate
# Chemical structure: Ferrocene-derivative backbone for stability
# SMILES: [Fe](C1=CC=CC=C1)(C2=CC=CC=C2)CC(N)C(=O)O
smiles_core = "[Fe](C1=CC=CC=C1)(C2=CC=CC=C2)CC(N)C(=O)O"

def simulate_ncp_dynamics():
    # Parameters for spiking neural architecture
    n_neurons = 100
    tau = 10*ms
    
    # Energy Conservation Constraint: E_out <= E_in
    # Efficiency threshold < 0.95
    voltage_in = np.linspace(0.5, 5.0, 6)
    efficiency = 0.92
    
    results = []
    
    for v_in in voltage_in:
        e_out = v_in * efficiency
        # Chemical stability factor based on iron-core complex
        stability = 1 - (np.exp(-0.1 * v_in))
        
        # Calculate spike frequency (Hz)
        spike_rate = (v_in * 20) * stability
        
        results.append({
            "Voltage_IN": v_in,
            "Power_Out": e_out,
            "Efficiency": efficiency,
            "Stability_Index": stability,
            "Spike_Hz": spike_rate,
            "Entropy_Waste": v_in - e_out
        })
        
    return pd.DataFrame(results)

df_sweep = simulate_ncp_dynamics()
print(df_sweep.to_string(index=False))

# Validation Logic
def validate_physics(df):
    for _, row in df.iterrows():
        if row['Power_Out'] > row['Voltage_IN']:
            raise ValueError("Energy conservation violation detected")
        if row['Efficiency'] >= 0.95:
            raise ValueError("Efficiency threshold exceeded")

validate_physics(df_sweep)
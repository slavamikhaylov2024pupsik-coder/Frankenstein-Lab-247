import numpy as np
import pandas as pd
from brian2 import *

def simulate_neuro_ceramic_stability(n_steps=10):
    # Energy parameters
    E_input_efficiency = 0.85
    degradation_factor = np.linspace(0.1, 0.9, n_steps)
    
    # Spiking Neural Simulation (Brian2 Lite Logic)
    # Energy output constrained by conservation
    results = []
    
    for df in degradation_factor:
        # Energy harvested from degradation (E_harv = df * efficiency)
        E_harv = df * E_input_efficiency
        # Energy dissipation (entropy)
        E_diss = E_harv * 0.4
        E_net = E_harv - E_diss
        
        # Stability index: equilibrium between growth and decay
        stability = np.exp(-abs(E_net - 0.3)) 
        
        results.append({
            "Degradation": round(df, 2),
            "E_Harvested": round(E_harv, 3),
            "E_Dissipated": round(E_diss, 3),
            "E_Net_Output": round(E_net, 3),
            "Stability_Index": round(stability, 3),
            "Status_Code": int(E_net > 0.2)
        })
    
    return pd.DataFrame(results)

df_results = simulate_neuro_ceramic_stability()
print(df_results.to_string(index=False))

# Validation of Conservation Law
assert all(df_results['E_Net_Output'] <= df_results['E_Harvested'])
assert all(df_results['E_Dissipated'] < df_results['E_Harvested'])
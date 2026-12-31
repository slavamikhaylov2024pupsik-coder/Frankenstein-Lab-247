import numpy as np
import pandas as pd

def simulate_entropy_cycle(degradation_rate, flux_efficiency):
    """
    Simulation of the Rigid-Fluid cycle.
    E_in: Energy from mechanical input and degradation.
    E_out: Controlled mechanical output.
    Efficiency constraint: < 95%.
    """
    steps = 6
    results = []
    
    for i in range(steps):
        # E_in = Mechanical load + (Decomposition of polymer)
        e_in = 100.0 + (degradation_rate * (i + 1) * 0.5)
        # E_out limited by degradation losses and thermodynamic efficiency
        e_out = e_in * flux_efficiency * (1 - (degradation_rate * 0.02))
        
        # Stability check: Rigidness increases with degradation rate
        rigidness = 1.0 / (0.1 + (degradation_rate * i))
        
        results.append({
            "Cycle": i + 1,
            "Energy_In": round(e_in, 2),
            "Energy_Out": round(e_out, 2),
            "Rigidness_Index": round(rigidness, 4),
            "Efficiency_Percent": round((e_out / e_in) * 100, 2)
        })
    
    return pd.DataFrame(results)

# Validation Sweep
sweep_data = simulate_entropy_cycle(degradation_rate=0.08, flux_efficiency=0.92)
print(sweep_data.to_string(index=False))

# Constraint Validation
assert sweep_data['Efficiency_Percent'].max() < 95.0, "Efficiency exceeds limit!"
assert all(sweep_data['Energy_Out'] <= sweep_data['Energy_In']), "Energy conservation violated!"
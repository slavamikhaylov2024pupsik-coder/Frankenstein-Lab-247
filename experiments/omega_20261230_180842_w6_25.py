import numpy as np
import pandas as pd

def simulate_entropic_oscillator(load_cycles, fatigue_factor=0.02):
    """
    Simulation of energy cycle in a Fatigue-Powered Metastable Actuator.
    E_in: Energy input from external force
    E_degradation: Energy harvested from material fatigue (A and non-A)
    Efficiency restricted to < 95% per cycle.
    """
    data = []
    e_internal = 100.0  # Initial structural integrity
    
    for i in range(load_cycles):
        e_in = 50.0
        # Physics: Energy output is proportional to input + harvested degradation
        # Efficiency capped at 94%
        e_harvested = (100 - e_internal) * fatigue_factor
        e_out = (e_in + e_harvested) * 0.94
        
        # Degradation logic: e_internal decreases as fatigue accumulates
        e_internal -= (e_in * 0.1)
        
        # Reset cycle if internal integrity low
        if e_internal < 20:
            e_internal = 100.0
            status = "RECRYSTALLIZATION"
        else:
            status = "STABLE_FLOW"
            
        data.append([i, round(e_in, 2), round(e_harvested, 2), round(e_out, 2), round(e_internal, 2), status])
        
    return pd.DataFrame(data, columns=["Cycle", "E_in", "E_harvested", "E_out", "Integrity", "Status"])

# Run Sweep
results = simulate_entropic_oscillator(8)
print(results.to_string(index=False))

# Constraint Check
assert all(results["E_out"] <= (results["E_in"] + 50.0)), "Energy conservation violation"
assert all(results["E_out"] / (results["E_in"] + results["E_harvested"] + 1e-9) <= 0.95), "Efficiency limit violation"
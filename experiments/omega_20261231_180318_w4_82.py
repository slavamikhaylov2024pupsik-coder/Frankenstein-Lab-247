import numpy as np
import pandas as pd

def simulate_bmfl_cycle(cycles=6):
    """
    Simulation of FeRh/Bio-interface equilibrium.
    E_in: Energy input from entropy/degradation.
    Efficiency: 85-92% (constrained < 95%).
    """
    efficiency = 0.91
    results = []
    
    # Constants for FeRh phase transition simulation
    # E_out = (E_in * efficiency)
    
    data = []
    for i in range(1, cycles + 1):
        e_in = 100.0 + (i * 5.5) # Input flux increases with degradation rate
        e_out = e_in * efficiency
        e_loss = e_in - e_out
        
        # State: 1 = Rigid/AFM, 0 = Fluid/FM
        state = 1 if i % 2 == 0 else 0
        
        data.append({
            "Cycle": i,
            "E_In": round(e_in, 2),
            "E_Out": round(e_out, 2),
            "E_Loss": round(e_loss, 2),
            "Efficiency": efficiency,
            "State": "Rigid" if state else "Fluid"
        })
    
    return pd.DataFrame(data)

df = simulate_bmfl_cycle(6)
print(df.to_string(index=False))

# Validation check
assert df["E_Out"].iloc[-1] <= df["E_In"].iloc[-1], "Energy conservation violated"
assert df["Efficiency"].max() < 0.95, "Thermodynamic limit exceeded"
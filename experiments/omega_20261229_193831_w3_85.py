import numpy as np
import pandas as pd

def entropy_engine_simulation(n_steps=10):
    # E_in: energy from environmental degradation
    # E_out: energy for synaptic spike
    # Efficiency is constrained by thermodynamic limits
    results = []
    e_in = 1.0 
    efficiency = 0.85
    
    # State variables: degradation_level (D), structural_integrity (S)
    d, s = 0.1, 0.9
    
    for t in range(n_steps):
        # Paraconsistent cycle: degradation triggers self-repair
        d_increment = 0.15 * s
        s_decrement = 0.1 * d
        
        # Energy balance: E_out = E_in * efficiency
        e_out = e_in * efficiency * (1 - d)
        
        # Update states
        d = min(1.0, d + d_increment - s_decrement)
        s = max(0.0, s - s_decrement + (d * 0.05))
        
        results.append({
            "Step": t,
            "Degradation": round(d, 4),
            "Integrity": round(s, 4),
            "E_In": round(e_in, 4),
            "E_Out": round(e_out, 4),
            "Efficiency": round(e_out / (e_in + 1e-9), 4)
        })
        
    return pd.DataFrame(results)

df = entropy_engine_simulation()
print(df.to_string(index=False))
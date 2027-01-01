import numpy as np
import pandas as pd

def simulate_entropy_oscillator(n_steps=10):
    # E_in: Input energy, E_deg: Degradation energy, E_out: Output work
    # Constraints: E_out <= E_in, efficiency < 0.95
    results = []
    e_in = 100.0
    efficiency = 0.85
    
    for i in range(n_steps):
        # Physical contradiction: Higher degradation increases structural impedance
        degradation = np.random.uniform(0.1, 0.5) * (i + 1)
        e_deg_recovery = degradation * 0.12  # Reclaimed energy
        e_out = (e_in + e_deg_recovery) * efficiency
        
        # Enforce conservation
        if e_out > e_in + e_deg_recovery:
            e_out = (e_in + e_deg_recovery) * 0.9
            
        results.append({
            "Cycle": i + 1,
            "E_In": round(e_in, 2),
            "Degradation": round(degradation, 2),
            "Recovery_E": round(e_deg_recovery, 2),
            "E_Out": round(e_out, 2),
            "Efficiency": round(e_out / (e_in + 1e-9), 2)
        })
        
    return pd.DataFrame(results)

df_results = simulate_entropy_oscillator(6)
print(df_results.to_string(index=False))

# Check constraints
assert (df_results['Efficiency'] < 0.95).all(), "Efficiency constraint violated"
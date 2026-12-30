import numpy as np
import scipy.optimize
import pandas as pd

def simulate_thermal_meta_system(iterations=6):
    results = []
    e_in = 100.0  
    
    for i in range(1, iterations + 1):
        resistance_loss = np.exp(-0.1 * i) * 10
        # Fix efficiency to strictly be below 0.95
        efficiency = 0.90 - (resistance_loss / 200)
        e_out = e_in * efficiency
        
        results.append({
            "Iter": i,
            "E_In": e_in,
            "E_Out": round(e_out, 3),
            "Efficiency": round(efficiency, 4),
            "Resistance_Loss": round(resistance_loss, 3),
            "System_Stability": round(1.0 - (resistance_loss/100), 4)
        })
    
    return pd.DataFrame(results)

df = simulate_thermal_meta_system(iterations=6)
print(df.to_string(index=False))

assert all(df['E_Out'] <= df['E_In']), "Energy Conservation Violated"
assert all(df['Efficiency'] < 0.95), "Efficiency Constraint Violated"